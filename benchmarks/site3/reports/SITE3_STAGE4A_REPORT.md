# Stage 4a: faster three-cell grant, and genuine GPU parallelism in the local X-C learner

**Run conditions.** Node `notch447`, Slurm job 17473747, 2026-11-25, 14:45–15:25 MST. Allocation remaining at close: about
2h25m. Hardware as in Stage 3f: RTX 6000 Ada (48 GB), 4 cores.

**Inputs.** All measurements reuse the Stage 3f fixtures, checkpoints and graph actors. Nothing was recaptured, no Slurm
job was submitted, and no long campaign was run.

**Convention.** Simulation trains ONE pooled model per architecture per independent run, from all active cells (21 at
full scale). Deployment means seven base stations, each running its own model on its own three cells. Every number
below is ONE site's elapsed time, measured directly, with the six other sites present as physical interferers in the
capture.

**Changes are isolated and opt-in.** No frozen tree was modified. Fingerprints after the work are unchanged: X
`0a4f8f8c…`, RWT `2c0f46ea…`, S `63e525c0…`, X inference `23ea33d8…`, R inference `629136f4…`. The four reserved X
seeds were not used.

---

## A. Time to a usable three-cell grant

### A1. What the grant consumer needs, and what produces it

**The consumer.** The downstream decoder (`decode_frozen_plan`) and the link layer read a `FrozenTransmitPlan`. Per
scheduled RBG it contains: `candidate_positions`, `physical_ues`, `layer_ue_position`, the frozen RZF `precoder`
(TX antenna × layer), `predicted_sinr` (from which MCS is chosen), `alpha`, and the plan's identity and geometry fields.

**The producer.** `freeze_transmitter_from_report` runs once per busy cell and needs:

* the selected candidates;
* their reported ranks, including HARQ rank overrides from the bridge;
* the site UEs' `effective_channels` and `csi_snapshot` rows for each scheduled RBG.

Nothing from other cells' UEs is read. The Stage 3f boundary test proved this: remote report rows were randomised and
the grants stayed bitwise identical.

**Where the time went (profile, 78 busy cells):**

| Item | Finding |
|---|---|
| Shared 21-cell report | 133 MiB per slot (`csi_snapshot` 840×18×4×192 complex64 = 88.6 MiB; `effective_channels` 44.3 MiB). The site's own 120 UEs are one seventh of that |
| `freeze` per busy cell | 23.3 ms, nearly all with 18 RBGs scheduled. The cost is a per-RBG Python loop of a small Sionna RZF plus a post-MRC SINR evaluation |
| Synchronizations | Each call ran about 67 `isfinite`/`any` checks forcing host syncs, including whole-report checks repeated for every cell even though the report doesn't change within a slot |

### A2. What was implemented (`site_bench/s4a/fast_grant.py`, opt-in)

1. **Site-only report transfer.** Once per slot, the site's own published UE rows (all seven per-UE fields) are copied
   into pinned host memory and sent with one non-blocking copy per field.
   * Site 0's UEs are global IDs 0–119, a prefix, so every global index used by the bridge, the plan (`physical_ues`)
     and the decoder is unchanged.
   * Other sites would need an index-offset field in the plan contract (not implemented).
   * Each UE row is that UE's complete legitimate report, so whatever interference information it carries is
     preserved.
2. **`freeze_fast`.** The same per-RBG numerical calls on identically shaped inputs, with these changes:
   * Report-wide invariant checks (shape, complex, finite over every UE row of the snapshot and effective channels) run
     **once per published report tensor pair**. The cache keys on tensor identity and version, and holds strong
     references so an id can't be reused.
   * The bridge rebuilds a report object per cell for HARQ rank overrides, so the rank checks still run on every call.
   * Every check on **changing** inputs is retained: scalar arguments, allocation validity, ≤ 8 UEs per RBG, 18 RBGs,
     geometry, candidate identity range/uniqueness/device, selected ranks in {1, 2}, ≤ 16 streams, RZF/SINR shapes,
     finiteness and non-negativity.
   * Data-dependent checks become device flags tested once at the end, raising the same messages.
   * Host bookkeeping happens in one transfer.
   * Value-preserving no-ops are skipped (`where(missing, 0, x)` when no edge is missing).
3. **`NOSYNC` mode.** Sync-free exact ports of the RZF wrapper (it calls Sionna's `rzf_precoding_matrix` directly, with
   the same arguments) and of the post-MRC SINR (the same op sequence; only `sinr_linear` is consumed). Their
   data-dependent checks become deferred device flags. The covariance path (`i_floor > 0`) still uses the original
   helper.

**Downstream boundary.** MCS selection from `predicted_sinr` and decoding happen in the link layer/PHY
(`finalize_causal_whole_grant_links`, `decode_frozen_plan`). This change does not touch them. The usable grant counted
here is the allocation plus the full frozen transmit plan on the host, the same boundary as Stage 3f.

### A3. Before / after (unsynchronized primary runs, synchronization at the output boundary)

**Sample.** 32 unique site slots × 5 timed repetitions = 160 slot samples per row, plus a warm-up pass. Graph actors,
greedy decoder.

**Columns.** Totals are site elapsed time from host observation to the third grant on the host. Stage columns are
means from separate stage-synchronized runs (2 repetitions, 64 samples).

| Site scheduler (3 cells) | p50 | p95 | p99 | max | Misses at 0.5 ms / 0.1 ms | transfer_in | prep | actor | legality/HARQ | grant (freeze) | output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| X-C before (graph + shared report) | 153.9 ms | 182.2 | 183.4 | 185.2 | 160/160, 160/160 | 20.2 | 6.6 | 34.4 | 13.6 | 60.8 | 1.8 |
| X-C + site report + `freeze_fast` | 121.6 | 149.6 | 150.3 | 152.9 | 160/160, 160/160 | 5.2 | 6.6 | 34.3 | 13.5 | 47.2 | 1.8 |
| **X-C + NOSYNC** | **114.9** (−25 %) | 143.2 | **144.7** | 145.1 | 160/160, 160/160 | 5.0 | 6.5 | 33.7 | 13.5 | **41.2** | 1.8 |
| R before (graph + shared report) | 129.5 | 160.1 | 160.8 | 161.4 | 160/160, 160/160 | 20.2 | 4.3 | 5.1 | 14.6 | 67.9 | 2.1 |
| R + site report + `freeze_fast` | 98.2 | 123.0 | 123.3 | 123.8 | 160/160, 160/160 | 5.4 | 4.4 | 5.0 | 14.8 | 54.6 | 2.1 |
| **R + NOSYNC** | **89.0** (−31 %) | 113.4 | **113.8** | 114.3 | 160/160, 160/160 | 4.9 | 4.3 | 5.0 | 14.6 | **47.4** | 2.1 |

**Unit-level freeze** (78 busy cells, 5 repetitions): reference 22.9 ms → fast 18.2 ms → NOSYNC 15.9 ms per busy cell.

### A4. Parity (`A_grant_parity*.json`, `freeze_parity.py`)

| Check | X-C | R |
|---|---|---|
| Allocation (decision) digests, before vs after / vs NOSYNC | 96/96, 96/96 | 96/96, 96/96 |
| Every consumer-visible plan field bitwise (identity and geometry fields, per band `rbg_index`, `candidate_positions`, `physical_ues`, `alpha`, `layer_ue_position`, `precoder`, `predicted_sinr`): all cells | 96/96 | 96/96 |
| … busy / empty (SilentCell) | 78/78, 18/18 | 78/78, 18/18 |
| … HARQ-retry cells | 52/52 | 52/52 |
| … missing-CSI public-beam cells | 18/18 | 18/18 |
| Unit freeze calls bitwise (fast full report / fast site report / reference site report / NOSYNC site report) | 78/78 each | (same grant path) |
| Floating-point differences | **none (exact)** | none |
| Failures / fallbacks | 0 / 0 | 0 / no fallback path |

**Result A:** a correct three-cell grant now arrives **25 % sooner for X-C (153.9 → 114.9 ms)** and **31 % sooner for R
(129.5 → 89.0 ms)**, with bitwise-identical grants. It is still about 180–230× over the 0.5 ms slot.

The largest remaining stages:

* the X actor, 34 ms;
* the 18-RBG freeze, 41–47 ms of small kernels;
* legality/HARQ checks, about 14 ms.

The next exact candidate is batching the RBGs of equal layer count inside the freeze. That changes reduction shapes, so
it would need a separate opt-in variant with measured differences.

**273 PRB.** The four-TTI 273-PRB compatibility run (Stage 3f revision: unchanged weights, no incompatibility) is a
**separate compatibility result**. No 273-PRB latency is claimed here.

---

## B. Genuine GPU parallelism in the SAME local X-C update

### B1. What is independent

**Data.** The validated 16-slot window update: cohort 12 fills the per-(TTI, cell) credit window and cohort 13 trains.
That is 48 cell records and 355 genuine components, under one behaviour-policy version, with mature first-ACK
feedback.

**Each PPO epoch replays every record** with the X actor (`replay_components` → teacher-forced `XCompletionBundleActor.rollout`).

**Inside one record the work is sequential:**

* goal/bundle round j depends on rounds < j through the `used`/`targeted` state and host-built proposals;
* residual stage j depends on stages < j.

**Across records the work is independent** within an epoch, because the parameters change only at `optimizer.step()`.
Replay uses no RNG: actions are teacher-forced, the generator is None, and there is no dropout.

**Gradient-free replays are 49 % of the mandatory update** (`replay_share.py`: 3 passes × 1.44 s out of about 8.85 s):

* the behaviour-likelihood check (1 pass);
* the post-epoch KL/drift check (2 passes).

The differentiable forward + backward makes up the other 2 passes.

### B2. Implementations tried (all opt-in, `site_bench/s4a/`)

| Variant | What runs together | Exact? | Mandatory (s) | Total (s) | Verdict |
|---|---|---|---:|---:|---|
| Original (sequential) | — | reference | 9.11–9.20 | 11.33–11.42 | baseline (actor sha `e59a1cc5…`) |
| **Prefetch, 2 streams (`prefetch_replay.py`)**: all no-grad replays of the update concurrently on parallel CUDA streams (worker threads); gradient path untouched | ~49 % of mandatory | **bitwise** | **7.93** | **10.15** | **adopted (opt-in)** |
| Prefetch, 3 streams | same | bitwise | 7.98 | 10.25 | no extra gain |
| Grouped no-grad inside a copied PPO loop (E1, 2 / 4 streams) | same | bitwise | 8.02 / 8.42 | 10.27 / 10.70 | equivalent; prefetch is simpler |
| All replays incl. differentiable forwards on side streams (E2) | ~100 % of the replays | **NO: nondeterministic** (`421f8d55…` or `e59a1cc5…` run to run) | 7.79–7.94 | 9.89–10.10 | **rejected**: a cross-stream race in backward/allocator; not usable |
| Process-parallel workers with ordered gradient accumulation (`procgroup_ppo.py`) | 100 % of the replays + per-record backward | **bitwise** (grads, reports, weights, Adam, RNG) | 10.81–10.91 | 13.35–13.51 | correct, but **slower**: without CUDA MPS separate processes time-slice the GPU, and MPS could not be started on this node |

**Why the gains are modest.** The X replay is host-bound: Python control flow, host-built bundle proposals and a host
sync per round. Threads share one interpreter lock, and processes can't overlap on the GPU without MPS. The
independent records do run together on the GPU, but the GPU was never the bottleneck.

### B3. Parity: original vs exact prefetch, same checkpoint, same RNG, same update

| Check | 16-slot window, 2 streams | 16-slot window, 3 streams | 64-slot block (same config both sides), 2 streams |
|  | | | (256-slot block, same config: 4,608/4,608 replay outputs, gradients, reports, weights `992eaba6…`, Adam, RNG all identical) |
|---|---|---|---|
| Replay outputs (component log-probs + entropies, every call, matched by record) | 288/288 identical | 288/288 | 1,152/1,152 |
| Behaviour log-probs / masks / PPO ratios (inside the replay outputs and old components) | identical | identical | identical |
| Gradients before clipping (both epochs) | identical | identical | identical |
| PPO reports (loss, gradient norm after clipping, KL, drift, behaviour error, accepted, changed tensors) | identical: epochs 0–1 accepted, loss 3.151012 / 3.149553 | identical | identical: loss 0.369125 / 0.367900 |
| Accepted optimizer steps | 2 / 2 | 2 / 2 | 2 / 2 |
| Weights | `e59a1cc5…` = `e59a1cc5…` | equal | `37375b22…` = `37375b22…` |
| Adam state (exp_avg, exp_avg_sq, step) | identical | identical | identical |
| CPU and CUDA RNG after the update | identical | identical | identical |

**The learning rule is unchanged:** same records, recorded actions, masks, advantages, baselines, objective, two epochs
and step boundaries. Only the scheduling of independent gradient-free forwards changes.

### B4. Learner timing (isolated, warm; one update; each trained slot counted once across epochs)

| Config | Implementation | Unique site slots | Cell records | Epochs / accepted steps | Mandatory | Diagnostics | Publish | Total | **Unique slots/s** | Share of 2,000 slots/s | Peak GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window 16 | original | 16 | 48 | 2 / 2 | 9.11 s | 2.21 s | 1.4 ms | 11.33 s | 1.41 | 0.071 % | 72 MiB |
| window 16 | **exact prefetch ×2** | 16 | 48 | 2 / 2 | **7.93 s** | 2.21 s | 1.5 ms | **10.15 s** | **1.58** (+12 %) | 0.079 % | 200 MiB |
| block_loo 64 | original | 64 | 192 | 2 / 2 | 36.53 s | 8.85 s | 1.4 ms | 45.38 s | 1.41 | 0.071 % | 72 MiB |
| block_loo 64 | **exact prefetch ×2** | 64 | 192 | 2 / 2 | **32.05 s** | 8.92 s | 1.4 ms | **40.97 s** | **1.56** (+11 %) | 0.078 % | 200 MiB |
| block_loo 256 | original | 256 | 768 | 2 / 2 | 145.45 s | 35.53 s | — | 181.01 s | 1.41 | 0.071 % | 72 MiB |
| block_loo 256 | **exact prefetch ×2** | 256 | 768 | 2 / 2 | **127.33 s** | 36.21 s | — | **163.55 s** | **1.57** (+11 %) | 0.078 % | 201 MiB |

The diagnostics (surrogate gradient) stay sequential because they are gradient-mode. The untimed warm-up (both
implementations) is reported in the JSON.

**Result B.** The SAME update processes **12 % more fresh records per second** with bitwise-identical results. The
exact parallelisable fraction is about 49 % of the mandatory update, and that part runs about 1.35× faster.

**Larger gains require removing the host-bound sequential replay.** In replay the actions are known, so a vectorised
teacher-forced X replay across records, with proposals precomputed from the recorded actions, is the next
implementation target. It was not attempted in this allocation.

### B5. Short contention check (validated changes only; `concurrent3.py`)

**Setup.** Scheduler: X-C graph + site report + `freeze_fast` NOSYNC. Learner: exact prefetch × 2, window 16, two
updates. Arrivals come from an independent 0.5 ms clock, newest-first with stale drop.

| Run | Window | Arrived | Served | Dropped | Served ≤ 0.5 ms | Grant latency p50 / p95 / p99 | Actor per slot p50 | Learner updates (each) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Scheduler only (Stage 3f revision path) | 60.1 s | 120,164 | 461 | 119,368 | 0 | 154.0 / 181.7 / 182.9 ms | 36.4 ms | — |
| **Scheduler only (Stage 4a path)** | 40.0 s | 80,011 | 458 | 79,395 | 0 | **100.6** / 142.9 / 144.7 ms | 22.7 ms | — |
| + learner (Stage 3f revision: original, window 16) | 57.2 s | 114,381 | 243 | 113,767 | 0 | 186.9 / 396.2 / 409.2 ms | 33.2 ms | 22.5 / 22.6 s |
| **+ learner (Stage 4a: exact prefetch, window 16)** | 51.7 s | 103,336 | 344 | 102,772 | 0 | **140.7** / 262.4 / 271.0 ms | 31.1 ms | **19.7 / 19.7 s**, actor sha `e59a1cc5…` (bitwise) |

Weight loads took 13 ms and were picked up 29–84 ms after publication.

**Caveat on the slot mix.** The served-slot mix under newest-first sampling differs from the isolated 32-slot sweep, so
the actor per slot is 22.7 ms here against about 34 ms isolated. Compare the contention rows with each other, not with
§A3.

---

## C. Deployment judgment

| Row | Workload | Units | Timing boundary | Value | Status |
|---|---|---|---|---|---|
| Pure actor inference, X-C (graph) | 3 cells sequential, 32 unique slots × 20 trials | ms per site slot | device-resident observation → complete decision on device | 29.3 p50 / 44.4 p99 | measured (Stage 3f revision; path unchanged) |
| Pure actor inference, R (graph) | same | ms per site slot | same | 4.14 / 4.32 | measured (Stage 3f revision; unchanged) |
| Complete 3-cell grant service, X-C | 32 unique slots × 5 reps | ms per site slot | host observation → third grant (allocation + frozen plan) on host | **114.9 p50 / 144.7 p99** (was 153.9 / 183.4) | **measured (Stage 4a)** |
| Complete 3-cell grant service, R | same | ms per site slot | same | **89.0 / 113.8** (was 129.5 / 160.8) | **measured (Stage 4a)** |
| Sionna simulation, 18 PRB | 21 active cells × 40 UEs, replay of recorded actions, 16 TTIs | wall s per 0.5 ms world TTI | channel + report + decode + link + packet/HARQ (scheduler side excluded) | 16.2 mean | measured (Stage 3f revision; unchanged) |
| Sionna simulation, 273 PRB | same, 4 TTIs, unchanged weights | wall s per TTI | same | 46.0 mean (compatibility only) | measured (Stage 3f revision) |
| Pure local training, X-C | 16 / 64 fresh unique site slots | unique site slots/s; s per update | mature data → weights published (Sionna, rollout, ACK wait excluded) | **1.58 / 1.56 slots/s** (10.15 s / 40.97 s) | **measured (Stage 4a, exact)** |
| Pure local training, 256 slots | 256 fresh unique site slots | s per update; slots/s | same | **163.55 s, 1.57 slots/s** (original 181.01 s) | **measured (Stage 4a, exact)** |
| Simultaneous scheduling + training | Stage 4a scheduler + exact learner, window 16 | ms per grant; s per update | arrival clock → grant; update wall | grant 140.7 / 271.0 ms; update 19.7 s; 0 deadlines met | **measured (Stage 4a, short)** |

**1. Does the complete scheduler issue all three grants on time?**
**No.** The best exact site scheduler takes 114.9 ms (X-C) or 89.0 ms (R) per slot at p50. All 160/160 measured slots
miss both 0.5 ms and 0.1 ms, and under contention 0 of 103,336 arrivals were served in time.

**2. At the measured learning throughput, what fraction of 2,000 slots/s could be trained on, and how old would the data
be when new weights go live?**

* **Isolated:** 1.58 unique slots/s, so **0.079 %**.
* **Running alongside the scheduler:** 16 slots per 19.7 s = 0.81 slots/s, so **0.041 %**. With the on-policy
  constraint (data must come from the current policy version), this is the sustainable sampled fraction.
* **Data age when new weights go live:** about the update time, so **≈ 19.7 s** contended (10.2 s isolated), plus 8.5 ms
  of collection and first-ACK maturity, for the 16-slot batch. For the 64-slot batch it is about 41 s isolated (contended
  64-slot not re-measured; the earlier factor of about 2× implies roughly 80 s, a **projection**).

**3. Has sampled adaptation improved packet service after a shift?**
**OPEN, untested.** It needs a paired closed-loop test: an adapting X-C site against the same starting policy held
frozen, on fresh non-reserved seeds, after a traffic or channel shift, reporting timely bytes and per-QoS outcomes. No
such harness exists yet.

**Five architecture anchors** (unchanged except where noted):

* **X-C:** the grant path is 25 % faster and the learner 12 % faster, both exact. Its learning is still site-local and
  sampled only; adaptation is untested.
* **R:** the grant path is 31 % faster, exact. Local training is blocked (21-cell critic and advantage).
* **T, W:** scheduling-path figures are as in Stage 3f. The Stage 4a grant path applies, since the same bridge and
  freeze are shared, but was not re-timed on their actors. Local training is blocked.
* **S:** as Stage 3f. Its labels are not live-observable.
* **X-A:** as X-C for scheduling (same actor class; not re-timed). Learning is blocked.

---

## Next commands (fixtures are node-local in `$SP`; regenerate per `SITE3_HANDOFF.md` if lost)

```bash
cd ~/ORAN_Site3_Deployment_Benchmark; PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
SP=<scratchpad>; FX=$SP/site3_fixture; FB=$SP/site3_fixture_block
# B at 256 slots: DONE in this allocation (commands kept for reproduction) -- about 6 min
$PY site_bench/s4a/learn_parity.py --fixtures $FX $FB --config block --block 16 --warm --grouped 0 --out site_bench/runs/s4a/B_P_b256_orig.json --digests site_bench/runs/s4a/B_P_b256_orig_digests.json
$PY site_bench/s4a/learn_parity.py --fixtures $FX $FB --config block --block 16 --warm --prefetch 2 --out site_bench/runs/s4a/B_P_b256_pf2.json --digests site_bench/runs/s4a/B_P_b256_pf2_digests.json
$PY site_bench/s4a/compare_learn.py site_bench/runs/s4a/B_P_b256_orig_digests.json site_bench/runs/s4a/B_P_b256_pf2_digests.json
# A on another site: needs a plan index-offset (site UEs are not a prefix) -- not implemented
```

**Unfinished, with no harness yet:**

* the closed-loop adaptation test (question 3);
* a vectorised teacher-forced X replay (the next B target);
* batching RBGs within the freeze (the next A target; not exact).

## Provenance

* Files: `site_bench/s4a/` (sha256 in `site_bench/s4a/SHA256SUMS`).
* Results: `site_bench/runs/s4a/`.
* Tests: `tests/test_stage4a.py` plus all earlier suites, **26/26 pass**, including the live boundary and freeze tests.
