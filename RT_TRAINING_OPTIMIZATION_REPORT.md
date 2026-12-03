# R/T End-to-End Training Acceleration (Phase IV continuation): Report

**Setup.** CHPC `notch447`, NVIDIA RTX 6000 Ada (driver 580.178.04), PyTorch 2.13.0+cu126, Sionna 2.0.1. Production
determinism settings were used: deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, TF32 off, 1 thread. The
geometry was 15 cells × 40 UEs × 18 PRBs (config `configs/rwt/fullscale/r_15cells_40ue_18prb_512cohorts.json`). Both
arms use `ORAN_RWT_TEACHER_IMPL=graph`. Implementation and reproduction steps are in `RT_TRAINING_IMPLEMENTATION.md`.

## Headline

| | Baseline (graph teacher) | Optimized: shared critic + CIR cache | Speedup |
|---|---:|---:|---:|
| **R warm cohort 0 (measured, production `Pilot.cohort`, same seed)** | **46.8 min** | **19.7 min** | **2.38×** |
| R warm cohort without the one-time cohort-0 warm start (from measured stages) | 34.2 min | 18.8 min | 1.82× |
| R autonomous cohort (from measured stages) | 19.7 min | 4.7 min | 4.17× |
| Fresh actor TTIs per GPU-hour, learning included: autonomous / warm | 48.8 / 28.0 | 203.6 / 51.2 | 4.2× / 1.8× |
| Actor-TTI collection latency (PHY + packets + actor) | 12.24 s | 11.25 s | 1.09× |
| Peak GPU memory / host RSS | 1.3 GB / 2.5 GB | 10.0 GB / 2.5 GB | the cache costs memory, see §3 |
| **512-cohort R campaign (ESTIMATE, real warm/taper/autonomous schedule)** | **≈190 h (7.9 d)** | **≈62 h (2.6 d)** | **≈3.1×** |

The 2× whole-cohort stretch target is met on the measured warm cohort (2.38×). The bitwise-only arm (exact critic plus CIR
cache) is a much smaller win: an estimated 174 h for 512 cohorts, 1.09×. Nearly all of the gain comes from the
**near-exact** shared critic fit. That mode is separately opt-in, and its numerical difference is characterised in §2.

## 1. Baseline (measured once, production entry point)

`RT.Pilot(config, ROOT, 'cuda:0').cohort(out)` is the same routine `scripts/run_rwt_pilot.py` drives. It was run with the
production torch settings and environment, and in-memory stage timers; no source edits. It was cohort 0, warm phase,
with 4 teacher episodes and the **cohort-0 teacher-value warm start, which did run**
(`teacher_value_warmstart=true`). The optimized arm ran the same.

| Stage, R warm cohort 0 | Baseline s | Optimized s |
|---|---:|---:|
| 4 teacher episodes `collect[teacher]`: PHY + graph teacher (56 s) + traces | 783.5 | 750.4 |
| ↳ critic warm start `teacher_values` ×4: freeze 207.0 → 15.1, fit 545.9 → 37.5 | 757.1 | 52.7 |
| imitation ×4 | 91.1 | 92.7 |
| actor collection, 16 TTIs | 195.8 | 180.0 |
| freeze_prefix_batch (advantages) | 80.4 | 4.9 |
| prefix PPO (4 epochs) | 40.1 | 40.6 |
| **fit_prefix_values (4 epochs)** | **855.6** | **49.9** |
| probes, checkpoint save | 7.1 + 0.24 | 7.2 + 0.39 |
| `world.policy_step` total, 80 TTIs, inside the collections | 911.4 | 862.6 |
| **cohort wall** | **2,807 s** | **1,179 s** |

**The R/T critic was 60% of the baseline cohort (1,689 s), and the PHY was 32%.** Captured inputs of every
freeze/fit/PPO call let the critic be replayed offline without Sionna. The captures were stored in node-local scratch
because the home quota is nearly full.

## 2. Critic: counts, changes and parity

**Measured counts** (R actor-phase capture; T is similar):

* 1,034 rows: 16 starts + 1,018 genuine prefixes.
* The reference runs 21 encoders and 21 prefix-conditioned per-cell blocks per row: 21,714 each, per pass. It also does a
  full frame `_tree_copy` and `validate()` per row, and 1 Adam step per epoch.
* **Distinct work:** 336 encoder calls (16 frames × 21) and **1,345 distinct per-cell prefix inputs (6.2%)**. Adjacent
  prefixes differ in about one cell.

| Critic call (real capture) | Reference | Optimized | Speedup | Parity vs reference |
|---|---:|---:|---:|---|
| R `freeze_prefix_batch`, mode `exact` | 77.7 s (control 77.0) | 4.79 s | **16.2×** | **bitwise**: initial values, targets, every advantage, scale; the subsequent PPO actor update (weights, Adam state, reports) is identical |
| T `freeze_prefix_batch`, mode `exact` | 81.0 s (control 80.7) | 5.30 s | **15.3×** | **bitwise**, including the subsequent T actor update with its subset selector |
| R `fit_prefix_values`, mode `exact` (staging only) | 811.3 s (control 813.8) | 791.6 s | 1.02× | **bitwise**: reports, gradients before clipping ×4 epochs, Adam moments/steps, weights |
| R `fit_prefix_values`, mode `shared` | 811.3 s | **48.8 s** | **16.6×** | near-exact (below) |
| T `fit_prefix_values`, mode `shared` | 859.6 s | **55.1 s** | **15.6×** | near-exact (below) |

**Reference vs reference** (independent copies, same RNG): bitwise identical for R freeze, R fit and T freeze.

**The shared fit is near-exact. It is NOT bitwise.**

* **Where it matches exactly:** forward predictions, per-row losses and the epoch-0 loss total are bitwise the reference's.
* **Gradients and losses:**
  * First divergence: epoch 0, gradient before clipping.
  * Relative L2 difference: about 9e-7 per epoch for T (8.3–9.2e-7); max absolute 1.1e-5 for R.
  * Clipped gradient norms agree to 9 significant digits in all epochs.
  * Later-epoch losses differ at about the 10th digit.
* **After 4 Adam steps:**
  * Weights: relative L2 difference 6e-9 (T); max absolute 8e-8 (T), 5e-7 (R).
  * Adam moments: max absolute 3e-8.
* **Cause:** it is the same gradient sum, accumulated in a different floating-point order.
* **The one visible per-tensor effect:** `representation.pool_score.bias` only shifts a softmax, so its true gradient is
  exactly zero. Adam turns rounding noise into roughly learning-rate-sized steps for it in *both* runs, and the
  summation order changes that noise. The regression test bounds every tensor by 2 × lr × steps and the overall relative
  L2 difference by 1e-5.

**In the closed loop** (integrated cohort vs baseline, same seed):
* Teacher-episode metrics, imitation rows, actor-collection metrics, timely fraction and the RNG saved in the checkpoint
  are **identical**.
* Critic weights after the cohort: relative L2 difference 1.6e-8.
* The actor after PPO: relative L2 difference 3.8e-7, because its advantages come from the near-exactly warm-started
  critic.
* Long-run divergence over hundreds of cohorts was **not** measured.

**Preserved in every mode:** silent-cell start rows and targets, physical GAE, masks, the `/len(rows)` denominator, loss
scale and unit map, clip-to-norm 1, one optimizer step per epoch and the epoch count, and T subset semantics (`selected` is
in the per-cell cache key). Caches are rebuilt after every optimizer step.

**Not done:**
* Batching rows across frames.
* Fusing cross-cell tails.
* Reusing cell results across the trainable/no-grad boundary.

Microbatching shared prefixes within a frame already removes about 94% of the per-cell work.

## 3. PHY: breakdown and CIR cache

Profile: 15 cells, R actor sampled, 6 TTIs (`results/phy_profile_R_cap*.json`).

**Per-TTI breakdown**

| | Non-report TTI | Report TTI (every 2nd) |
|---|---:|---:|
| Total | ≈5.6 s | ≈23.8 s |
| CIR generation (Sionna channel model) | ≈3.0 s | ≈15.8 s |
| `publish` (CSI report) | — | ≈17.9 s, of which CIR generation is most |
| Decode-side `ChannelSlice.read` (including its CIR generation) | ≈3.2 s | ≈3.3 s |
| Actor forward | 0.2 s | 0.2 s |
| Remaining (frequency conversion, interference/decoding, packets, HARQ) | <0.5 s | <0.5 s |

**12-entry cache**
* The report needs all 600 receivers' CIRs at the report TTI.
* 424 regenerations in 6 TTIs, about 140 per report TTI, roughly 20% of generations.
* Reuse distance 277–711 generations (median 501).
* Each entry is 3.1 MB on the GPU.

**Exactness of a larger cache**
* A direct test shows generation, regeneration and cache hits leave **every** RNG field unchanged. The fields are global
  Python/NumPy/torch-CPU/CUDA, plus Sionna's seed and its Python, NumPy and torch generators.
* A regenerated CIR is bitwise equal to the first.
* With capacity 2400, all 6 per-TTI digests are identical: CSI snapshot, effective channels, public rates, report validity,
  decisions and transport records.
* The closed-loop checkpoint RNG is bitwise identical.
* Episode-specific fading, measurement noise, interference, HARQ/ACK and report timing are untouched.

**Gain:** regenerations go to 0. Report TTIs drop by about 3.4 s. The 6-TTI profile shrinks by 11.2% (89.7 → 79.7 s);
inside the full cohort, `policy_step` drops 5.4% (911 → 863 s).

**Mechanism.** The opt-in cache lives in `rwt/cir_cache.py` and is installed by `rwt/collection.py`. The protected original
radio file is unchanged; see §7.

**Cost:** about 7.4 GB of GPU memory at 2400 entries. **Recommended capacity: 768** (about 2.4 GB), which covers the
maximum measured reuse distance of 711. This smaller value was not separately timed.

## 4. 512-cohort forecast (ESTIMATE)

The real `Curriculum` schedule for 512 cohorts has 51 warm, 102 taper and 359 autonomous cohorts, with 367 teacher episodes
in total. Each cohort's cost is built from measured stage times:
* per teacher episode: collection + imitation;
* per cohort: actor collection, freeze, PPO, fit, probes and save;
* the critic warm start only in cohort 0.

| Arm | Warm cohort | Autonomous cohort | 512 cohorts |
|---|---:|---:|---:|
| Baseline, graph teacher | 34.2 min | 19.7 min | **190 h (7.9 d)** |
| Exact critic + cache, all bitwise (component estimate) | 31.8 min | 17.9 min | 174 h (7.3 d) |
| **Shared critic + cache** (built from the measured optimized cohort; the component estimate is 62.7 h) | **18.8 min** | **4.7 min** | **62 h (2.6 d)** |

These are estimates: cohort costs vary with traffic and with prefix counts as the policy changes, and only cohort 0 was
measured.

## 5. Remaining bottleneck and the maximum next gain

In the optimized autonomous cohort (4.7 min), actor collection (PHY + packets + actor) takes 180 s, which is 64%. PPO takes
41 s, the shared fit 50 s, freeze 5 s and probes 7 s.

In the optimized warm cohort (18.8 min), the 4 teacher episodes' PHY takes about 750 s, which is 67%.

So **Sionna CIR generation is now the bottleneck**: about 580 fresh per-receiver channel-model calls per report TTI, and
about 140 per non-report TTI, all serial.

**Upper bound** if PHY cost went to zero (not achievable; a bound only):
* autonomous cohort ≈ 1.8 min;
* warm cohort ≈ 4.4 min;
* 512 cohorts ≈ 20 h.

A realistic next step is to batch the per-receiver Sionna calls while keeping the per-receiver seeds. It needs its own
exactness study: Sionna's batched draws must reproduce the per-receiver streams, or the result is a separately labelled
statistical variant.

## 6. Tests and integrity

| Suite | Result |
|---|---|
| New `tests/rl/test_rt_critic_fast.py`, working tree | 8/8 pass (cached forward bitwise on CPU and CUDA; exact fit bitwise; shared fit within bounds; selector; fallback; CIR-cache LRU equivalence and protected radio file unchanged; file scope) |
| **All suites, working tree**: 8 critic + 11 teacher + 246 existing (including the frozen release contracts) | **265/265 pass** |
| **All suites, scratch copy of the frozen tree with `RT_TRAINING_PATCH.diff` applied** | **265/265 pass, 0 skipped** |

On the critic tests: the first pipeline run of the CPU shared-fit case failed on a too-strict per-tensor tolerance, on
`pool_score.bias` (§2). The test now uses the principled Adam bound; both CPU and CUDA cases pass.

**Integrity** (`RT_TRAINING_SOURCE_SHA256.txt`, `e2e_opt/provenance/immutability_audit.json`):
* The frozen tree is unchanged, verified by per-file SHA256 against hashes taken at the start.
* The R `cohort_001`, W `cohort_012` and T `cohort_013` checkpoints are unchanged.
* The patch applies with `patch -p1` (return code 0) and reproduces every file.

**Fingerprints**

| Tree | Fingerprint |
|---|---|
| Frozen (and the `RWT_SOURCE_SHA256` file) | `b64c7826…875a11` |
| Teacher tree | `2c0f46ea…95951c41` |
| This tree | `87f5f617…87902309` |

No fingerprint, strict resume or contract check was weakened. The frozen campaign cannot be resumed under the patched tree
without a deliberate re-baseline.

## 7. What remains unmeasured, and the failures along the way

* **Unmeasured or estimated:**
  * T integrated cohort (T was measured only by critic replay on a real T capture).
  * Taper and autonomous cohorts (estimated from the measured stages).
  * Long-run training divergence of the shared mode.
  * Cache capacity 768 timing.
  * Resume equivalence of an optimized run across a checkpoint (the critic caches do not persist, and the CIR cache is
    rebuilt per world, so neither enters checkpoints).
* **Failures and harness issues**
  * **A release contract was violated, then fixed.** The first cache implementation edited
    `simulator/phase4_temporal_radio.py`, which the frozen release protects (`rwt_release/original_files.json`). The
    existing test `tests/rwt/test_contracts.py::test_original_source_preserved_except_explicit_action_adapter` caught
    it. The edit was reverted (the file is byte-identical to the frozen release) and re-implemented in the unprotected RWT
    layer. The re-implementation was re-verified: identical digests, 0 regenerations, identical timing. The test was not
    weakened.
  * First baseline attempt: the capture failed to pickle a `mappingproxy`. Fixed, and 4 minutes were lost.
  * The detached pipeline's first wait loop matched a stale shell command line, so the GPU sat idle for 30 minutes. Fixed.
  * The profiler's RNG digest hashed a `repr()` of nested state and differed between cache capacities. The direct RNG test
    and the checkpoint comparison show the RNG is identical, so the digest was a measurement artifact.
* **Unchanged:** the 512-cohort campaign was not submitted, and no Slurm jobs were created.
