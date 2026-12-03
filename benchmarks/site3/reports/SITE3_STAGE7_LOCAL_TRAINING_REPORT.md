# Stage 7: genuinely site-local learner updates (one base station: cells 0–2, 40 UEs per cell)

**Run conditions.** 2026-11-29, notch447, Slurm job 17546513, one RTX 6000 Ada. This is an opt-in path
(`site_bench/s7/site_local.py`); frozen trees, checkpoints and prior results are unchanged.

**Convention.** Full-scale simulation keeps one shared model per architecture per run, trained on pooled data from all
active cells. This benchmark measures **one independent site model**.

**Label.** Compute feasibility only. Learning quality needs separate evidence.

## R (complete, verified)

**What the local path changes.** The definitions are in the `site_local.py` docstring.

| Quantity | Native (padded) | Local |
|---|---|---|
| Critic input | 21-cell `PublicWorldFrame` | the site's 3 cell tensors + the 3 × 3 intra-site links |
| Critic computation per row | 21 E64 encoder passes, 22-token cell attention | 3 encoder passes, 4-token attention; the global token is the mean of 3 |
| Targets | component GAE per cell, [T, 21, 44] | the site's own feedback rows, [T, 3, 44] |
| Prefix advantage | mean over **21** cells of (Δreward − duals · Δcosts), 21 dual rows | mean over **3** site cells, the site's own 3 dual rows |
| Critic loss | masked mean over 21 cells' valid elements | masked mean over 3 cells' valid elements (same per-element normalization) |
| Unchanged | actor, action space, PPO objective/clip/entropy/trust guards, 4 PPO + 4 critic epochs, 225 rows per epoch (16 starts + 209 genuine prefixes), loss scale 1024, clipping | |

**Checkpoint.** `rwt-long-15cells…/r/segment-0/cohort_001.pt`, loaded strictly. The critic weights and critic Adam
state are reused unchanged in both arms (every parameter shape is cell-count independent); nothing was
freshly initialised.

**Workload.** 16 distinct site slots = 48 cell decisions (isolated three-cell world, Stage 6 protocol and actor seed),
the same saved records in both arms. Run on one RTX 6000 Ada; no fast critic mode exists in the RWT tree, so both arms
use the reference critic.

| R | Full update | Critic freeze | Actor PPO | Critic fit | Encoder calls in the fit (rows × cells × epochs) | Actor steps | Critic steps | Peak GPU |
|---|---:|---:|---:|---:|---|---|---|---:|
| padded (native) | **213.3 s** | 17.9 | 8.1 | 187.2 | 225 × **21** × 4 = 18,900 | 4/4 accepted | 4 | 110 MiB |
| **local** | **39.5 s** | 2.9 | 8.1 | 28.4 | 225 × **3** × 4 = 2,700 | 4/4 accepted | 4 | 77 MiB |
| local, records from the 21-cell world (all 7 sites transmitting) | 38.8 s | 2.9 | 8.0 | 27.9 | 3 cells per row | 4/4 accepted | 4 | — |

* **Compute saving, isolated.** The critic fit on identical local targets, from the same critic state (225 rows × 4
  epochs), took **184.9 s with the padded 21-cell forward vs 28.3 s with the compact 3-cell forward (6.5×)**.
* **Numerical / objective change.** The compact critic's context changes (it attends over 3 cells, not 21), so losses
  differ slightly: 29.95 → 28.24 padded vs 30.01 → 28.41 compact. The advantage changes from a 21-cell mean to a 3-cell
  mean. The actor weights therefore differ between arms (padded `f20215bf…` vs local `4d829223…`).
* **Locality proof** (21-cell-world records). Scrambling every remote training field gives **bit-identical** actor
  (`2ada5501…`) and critic (`b34d6075…`) weights and an identical advantage scale. The fields scrambled were: remote
  feedback rows, remote frame cells, every link touching a remote cell, and remote price rows. Local CSI was kept fixed.
* **Excluded from learner time.** Collection: 39.2 s (3-cell world), 277.4 s (21-cell world). Teacher-episode
  generation (Stage 6): 69.1 s. Imitation (learner, warm phase only, Stage 6): 4.6 s.

## T (complete, verified)

**Setup.** Same principle and path as R. T's subset selector is part of the actor, so it runs unchanged in PPO.
Checkpoint: `…/t/segment-2/cohort_013.pt`, loaded strictly; critic weights and Adam state reused. Fixture: 16 isolated
three-cell slots (48 decisions; 204 critic rows per epoch = 16 starts + 188 genuine prefixes).

| T | Full update | Critic freeze | Actor PPO | Critic fit | Encoder calls in the fit | Actor steps | Critic steps | Peak GPU |
|---|---:|---:|---:|---:|---|---|---|---:|
| padded (native) | **197.0 s** | 16.0 | 12.8 | 168.2 | 21 per row (21,900 total) | epoch 1 accepted, **epoch 2 rejected** (post-update KL/log-ratio guard) | 4 | 110 MiB |
| **local** | **46.7 s** | 2.6 | 18.4 | 25.6 | 204 × **3** × 4 = 2,448 | epochs 1–2 accepted, **epoch 3 rejected** | 4 | 77 MiB |

* **The arms ran different numbers of PPO epochs** (2 vs 3) because the trust guard fired at different epochs under
  the different advantage. That is why local PPO takes longer (18.4 s vs 12.8 s). The rejections are genuine and kept.
* **Compute saving, isolated** (identical local targets, same critic state, 204 rows × 4 epochs): **168.7 s padded vs
  25.8 s compact (6.5×)**.
* **Locality:** scrambling every remote field gives bit-identical actor (`4f2f2a4c…`) and critic (`0365cfcd…`) weights.

## X-A (complete, verified)

**Setup.** X-A's own critic is `XPhysicalPrefixValue`: the conditioned full-pool representation, value unit 1024 and
zero cold-prior heads; the same scale is used in the local path. Native order: freeze → PPO (2 epochs, no gate in
`X_native.json`) → critic fit (2 epochs). Checkpoint: `snapshot_12cohort/train/ref_b0`, full learner state loaded
strictly; critic weights and Adam state reused. Fixture: 16 isolated three-cell slots (48 decisions; 405 critic rows
per epoch = 16 starts + 389 genuine X prefixes).

| X-A | Full update | Critic freeze | Actor PPO | Critic fit | Encoder calls | Actor steps | Critic steps | Peak GPU |
|---|---:|---:|---:|---:|---|---|---|---:|
| padded (native) | **209.0 s** | 31.6 | 9.8 | 167.5 | 21 per row (25,755 total) | 2/2 accepted | 2 | 110 MiB |
| **local** | **39.5 s** | 4.9 | 9.6 | 24.9 | freeze 1,215 = 405 × **3**; fit 2,430 = 405 × 3 × 2 | 2/2 accepted | 2 | 77 MiB |

* **Compute saving, isolated:** 168.3 s padded vs 25.6 s compact (6.6×), on identical local targets.
* **Locality:** bit-identical actor (`c9589454…`), critic and advantage scale under remote scrambling.

## W (complete, verified)

**Inputs, verified.**

* **Critic.** The unconditioned full-pool critic (`PhysicalUnitValue`) runs on the 3 local cells: 80 critic rows (16
  value passes + 4 epochs × 16), all 3 cells per row.
* **V-MPO advantage per world TTI.** Native: `network_lagrangian` over all 21 cells of the component GAE (mean over
  21). Local: the site's own 3 feedback rows and 3 dual rows, mean over 3. Both use the same decision-TTI rule (12 of
  the 16 TTIs carry a genuine site decision).
* **Unchanged:** the V-MPO step, eta/alpha duals, top-half elites, exact masked-KL checks and rollback, and 4 epochs.
* **Trust budget.** `epsilon_kl` = 0.02 × controlled cells: native 0.42 (21 cells), local **0.06** (3 cells). This
  documented normalization change affects acceptance only.

Checkpoint: `…/w/segment-1/cohort_012.pt`, loaded strictly.

| W | Full update | Critic values + advantage | Actor V-MPO | Critic fit | Encoder calls in the fit | Actor steps | Critic steps | Peak GPU |
|---|---:|---:|---:|---:|---|---|---|---:|
| padded (native) | **45.4 s** | in update | 38.1 | 6.6 | 21 per frame | 4/4 accepted | 4 | 5.67 GB |
| **local** | **39.5 s** | 0.23 | 38.1 | 1.14 | 192 = 16 frames × **3** × 4 | 4/4 accepted | 4 | 5.67 GB |

* **Compute saving, isolated:** critic fit 6.82 s padded vs 1.12 s compact (6.1×).
* **W is actor-bound.** The V-MPO replay over 18 RBGs × 1,013 groups per decision costs 38 s in both arms, so the
  three-cell critic saves only about 6 s.
* **Locality:** bit-identical actor and critic under remote scrambling.

## X-C (reference reused)

X-C has no critic; its credit and PPO already use only cells 0–2. The verified site-local 16-slot update was:

* **10.15 s** with the exact prefetch (Stage 4a: mandatory 7.93 s + diagnostics 2.21 s);
* 11.6 s original; 12.0 s in the isolated world (Stage 6).

Locality was verified bitwise in Stage 3f and Stage 5 (payload reproduction), on the same RTX 6000 Ada model, so it
was not rerun.

## S (blocked in this pass)

A true three-cell S needs all of these, beyond the representation:

1. a compact `JointAllocationQ` (it uses the same `NetworkRepresentation`; its per-cell multiplier and summary
   averages would also move to 3 cells);
2. a 3-cell dual relabelling (`relabel_frame`);
3. `[3,18,40]` joint allocations in the world-MPO candidate sampler;
4. a 3-cell scalar reward in the Retrace targets (`scalar_reward` / network Lagrangian);
5. 3-cell matched-branch contrast pairs (`slice_branches`, `compare_selected_slices`);
6. a three-cell-only replay (at least 2 cohorts = 32 warm transitions);
7. CUDA-graph fast paths re-captured at the new shapes.

**The measurement also depends on simulated ADD/STOP branch labels:** about 26 min of Sionna per branch cohort at
3 × 40 (Stage 6: 528 branch TTIs, 1,549 s).

**Estimated cost:** about 1–1.5 h of implementation plus about 1 h of runs (one shared branch fixture, then two world
updates of about 15 min each). That does not fit safely after verifying the other five in this allocation.

**Baseline kept.** Stage 6 padded S: pure learner 889.1 s (world update 876.5 s) on a mixed replay.

**Next step.** Implement `site_bench/s7/s_local.py` per items 1–7, then:

* collect: `run_world` ×2 cohorts at 3 × 40;
* build branches once and save them;
* run padded vs local world updates.

## Summary: one 16-slot site update (48 cell decisions), RTX 6000 Ada, synchronized

| Arch | Fresh slots / replay | Cells processed by the critic (per row) | Actor training (s) | Critic training (s) | **Total mandatory learner (s)** | Diagnostics / publication (s) | Peak GPU | Status | Fits a 60 s refresh? Remaining |
|---|---|---|---:|---:|---:|---|---:|---|---|
| R | 16 / none | **3** (padded: 21) | 8.1 | 31.3 (freeze 2.9 + fit 28.4) | **39.5** (padded 213.3) | publication ≈ 3 ms | 77 MiB | measured | **yes, ≈ 20 s** |
| T | 16 / none | **3** (21) | 18.4 (3 epochs, 3rd rejected) | 28.2 | **46.7** (padded 197.0) | ≈ 3 ms | 77 MiB | measured | **yes, ≈ 13 s** |
| W | 16 / none (12 decision TTIs) | **3** (21) | 38.1 (V-MPO 4/4) | 1.4 | **39.5** (padded 45.4) | ≈ 3 ms | 5.67 GB | measured | **yes, ≈ 20 s** |
| X-A | 16 / none | **3** (21) | 9.6 | 29.8 | **39.5** (padded 209.0) | — | 77 MiB | measured | **yes, ≈ 20 s** |
| X-C | 16 / one fill cohort (credit window) | no critic (3-cell credit) | 7.93 (exact prefetch) | — | **7.93** (10.15 with diagnostic) | diagnostic 2.21; publication 1.5 ms | 200 MiB | measured (reused) | **yes, ≈ 50 s** |
| S | — | (21 in Stage 6) | — | — | — (Stage 6 padded 889.1) | — | — | **blocked in this pass** | no (padded) |

**Excluded from learner time.** Collection (Sionna + actor): 39–40 s per isolated 3-cell cohort; 277 s for a
21-cell-world cohort. Teacher episodes (R/T/W warm phase): 69–71 s. Imitation (learner, warm phase only, Stage 6): R
4.6 s, T 7.6 s, W 14.1 s. S branch generation: 1,549 s.

**Two effects, kept apart:**

1. **Padding removal** (pure compute, identical local targets): critic fit 6.1–6.6× faster.
2. **Local learning signal** (an objective change): the advantage is averaged over 3 cells instead of 21, the critic
   context is 3 cells, and W's KL budget is 0.06 instead of 0.42. Weights differ between arms, and T's PPO stopped at a
   different epoch.

Learning quality is not evaluated here.

## Reproduction

```bash
cd ~/ORAN_Site3_Deployment_Benchmark; export CUBLAS_WORKSPACE_CONFIG=:4096:8; PY=~/miniconda3/envs/oran_scheduler/bin/python; SP=<scratchpad>
for A in R T; do $PY site_bench/s7/prefix_local_bench.py --arch $A --fixture $SP/s7_${A}_iso3.pt --collect --world 3
  for ARM in local padded isolate; do $PY site_bench/s7/prefix_local_bench.py --arch $A --fixture $SP/s7_${A}_iso3.pt --arm $ARM --out site_bench/runs/s7/${A}_${ARM}_iso3.json; done
  $PY site_bench/s7/prefix_local_bench.py --arch $A --fixture $SP/s7_${A}_iso3.pt --arm local --scramble --out site_bench/runs/s7/${A}_local_iso3_scrambled.json; done
$PY site_bench/s7/prefix_local_bench.py --arch R --fixture $SP/s7_R_w21.pt --collect --world 21    # 7-site world capture (~5 min)
$PY site_bench/s7/prefix_local_bench.py --arch R --fixture $SP/s7_R_w21.pt --arm local [--scramble]
./site_bench/s7/run_XA_W.sh                                                                          # X-A and W, all arms
```

## Stage 7S: Architecture S, genuinely three-cell (SIMULATOR-ASSISTED: consumes matched ADD/STOP branch labels)

**Run conditions.** 2026-11-29, notch447, Slurm job 17546513, one RTX 6000 Ada. Validated S tree
(`~/ORAN_S_Training_Optimization`, fingerprint `63e525c0…`, unchanged).

**Code.** All changes are opt-in, in `site_bench/s7/s_gen.py` and `s_local_bench.py`; the central S implementation is
untouched.

**Checkpoint provenance.** R1 learner state (`oran-s-d3b-r1/…/checkpoint.pt`, version 4): actor, world-Q twins and
target twins, prefix model, all optimizers and RNG. Its 2-cell / 12-UE replay and contrast history were **discarded**.

**Clean three-cell history** (`s_gen.py`). World: 3 active cells × 40 UEs, other 18 cells silent.

| Cohort | Role | Collection (Sionna) | Transitions | Branch labels |
|---|---|---:|---:|---|
| 4 | history; a branch cohort (`prefix.every_cohorts = 2`) | 49.0 s | 16 | **16 matched ADD/STOP pairs** from **528 branch TTIs, 1,559.5 s of Sionna** (one-time label generation) |
| 5 | measured cohort: **16 fresh site slots** (48 cell decisions); not a branch cohort | 47.2 s | 16 | — |

* The learner state was saved exactly where native `run_cohort` calls `fit_teacher` / `update_world` / `fit_prefix`:
  32 replay transitions (16 historical + 16 fresh) and 16 contrast rows, all three-cell.
* No learner update ran during the history fill. That is a deviation from the native schedule, which would also have
  updated after cohort 4. It is disclosed here.

**Three-cell path (local arm).**

* **Data:**
  * replay frames become 3-cell `LocalFrame`s (the site cells plus the 3 × 3 intra-site links);
  * allocations become [3, 18, 40] and feedback [3, 44];
  * only the site's shortlists and retries are kept;
  * contrast rows: `delta_components` [3, 44], 3-cell contrast frames, ADD/STOP incidences [3, 18, 40];
  * prices [3, 43].
* **Code:** `JointAllocationQ.forward`, `relabel_frame` and `allocation_from_traces` are generalised to N = 3 (same
  weights, same operations).
* **Scalarisation:** `scalar_reward` and the contrast label are means over their rows, so they become means over the 3
  site cells.
* **Normalization (documented):**
  * return scale = N × 1e6 / (8 × packet bytes): 21 → 3;
  * world-MPO trust checks: accept `kl ≤ 2 × 0.02 × N`, dual target `0.02 × N`: 21 → 3.
* **Unchanged:** actor, action semantics, Retrace targets (horizon 4, 128 regression steps, batch 16), the
  matched-contrast fit, 8 world-MPO updates × 2 epochs, the teacher and prefix fits, and every acceptance and skip
  check.
* **Fast paths:** the validated CUDA-graph and no-gradient-reuse paths hard-code 21 cells (`world_q_graph.py`,
  `world_q_fast.py`, `world_targets_reuse.py`). The local arm is therefore the **eager reference**
  (`ORAN_S_CRITIC_IMPL=reference ORAN_S_NOGRAD_REUSE=0`).

**Executed-code verification.**

* Every Q call received a `(3, 18, 40)` allocation and a 3-cell relabelled frame.
* All **13,104** Q / representation rows encoded **3 cells** (encoder counter).

**Result, local arm.**

| S, local (3 cells, eager reference) | Seconds | Encoder calls | Notes |
|---|---:|---:|---|
| teacher fit | 3.2 | 64 | 9 demonstrations |
| **world update** | **490.5** | 41,898 | Retrace sweep + contrast fit 413.1; world-MPO actor improvement 46.4; target bookkeeping ≈ 31 |
| prefix fit | 5.4 | 780 | 16 contrast rows |
| **pure learner total** | **499.1** | | peak GPU 98 MiB |

* **World-MPO:** 8 updates. 7 ran 2/2 accepted epochs; 1 was skipped by the native "unreliable or tied Q rankings"
  check, a genuine outcome.
* **Retrace:** 128 regression steps over 32 transitions.
* **Excluded from learner time:** ordinary collection, 47.2 s for the measured cohort (49.0 s for the history cohort);
  branch-label generation, 1,559.5 s once per branch cohort (every 2 cohorts in the native schedule).

**Locality (verified).** The local update was rerun with every outside-site private field scrambled. Local records and
labels were fixed. The fields scrambled were: remote frame cells and every link touching a remote cell, remote
feedback rows, remote allocation rows, remote rows of every contrast's `delta_components` and ADD/STOP incidences, and
remote price rows. Result:

* **bit-identical** actor (`a32b757f…`), world-Q twins (`6e66cd00…`) and prefix model (`cd319d5b…`);
* identical world-MPO acceptance (7 × 2/2 epochs, 1 skipped) and identical shapes;
* learner time 496.5 s (vs 499.1 s).

**Padded comparison: NOT COMPLETED.** The padded (native 21-cell, graph + reuse) run was in progress when the
allocation on notch447 was lost (2026-11-29, about 02:00). Its result was never written, and the node-local fixture was
lost with the node. The next allocation (notch475) has a different GPU (A800 40GB), so a padded rerun there would not
pair with the RTX 6000 Ada local number. A matched comparison needs both arms on one GPU, about 55 min:

```bash
ORAN_S_CRITIC_IMPL=graph ORAN_S_NOGRAD_REUSE=1 python site_bench/s7/s_gen.py $SP/s7s_fixture.pt                                  # ~28 min (branches)
ORAN_S_CRITIC_IMPL=reference ORAN_S_NOGRAD_REUSE=0 python site_bench/s7/s_local_bench.py --fixture $SP/s7s_fixture.pt --out site_bench/runs/s7s/S_local_<gpu>.json --arm local
ORAN_S_CRITIC_IMPL=graph ORAN_S_NOGRAD_REUSE=1 python site_bench/s7/s_local_bench.py --fixture $SP/s7s_fixture.pt --out site_bench/runs/s7s/S_padded_<gpu>.json --arm padded
```

Historical context only: Stage 6 padded S, 889.1 s on a mixed 2-cell / 3-cell replay.

**60 s verdict for S.** Learner compute is **499 s per 16-slot update, which does not fit a 60 s refresh** (≈ 8.3×
over), even before label generation.

**Labels.** Labels come from the simulator: matched physical slice branches from saved root states. They cost 1,559.5 s
of Sionna per branch cohort (every 2 cohorts), and a live site cannot observe both branches.

**Fast paths.** The CUDA-graph and reuse paths are 21-cell-only. A three-cell port is the next engineering lever: in the
padded runs they gave 3.31× on the world update.

## Updated summary: one 16-slot site update (48 cell decisions), synchronized, one RTX 6000 Ada

| Arch | Fresh slots / replay history | Cells processed by the critic | Actor training (s) | Critic training (s) | **Total mandatory learner (s)** (padded) | Diagnostics / publication | Peak GPU | Status | Fits a 60 s refresh? Remaining |
|---|---|---|---:|---:|---:|---|---:|---|---|
| R | 16 / none | **3** | 8.1 | 31.3 | **39.5** (213.3) | ≈ 3 ms | 77 MiB | measured | yes, ≈ 20 s |
| T | 16 / none | **3** | 18.4 | 28.2 | **46.7** (197.0) | ≈ 3 ms | 77 MiB | measured | yes, ≈ 13 s |
| W | 16 / none | **3** | 38.1 | 1.4 | **39.5** (45.4) | ≈ 3 ms | 5.67 GB | measured | yes, ≈ 20 s |
| X-A | 16 / none | **3** | 9.6 | 29.8 | **39.5** (209.0) | — | 77 MiB | measured | yes, ≈ 20 s |
| X-C | 16 / one window-fill cohort | no critic (3-cell credit) | 7.93 | — | **7.93** (10.15 with diagnostic) | diag 2.21; publish 1.5 ms | 200 MiB | measured (reused) | yes, ≈ 50 s |
| **S** (simulator-assisted) | 16 fresh + 16 historical transitions; 16 matched contrasts | **3** (world-Q, 13,104 rows) | world-MPO 46.4 + teacher 3.2 + prefix-actor (in 5.4) | Retrace sweep + contrast fit 413.1 | **499.1** (eager reference; padded comparison not completed) | — | 98 MiB | measured (local only) | **no** (≈ 439 s over) |

* **S label cost** (separate, simulation): 1,559.5 s per branch cohort.
* **Collection** (Sionna): 47–49 s per S cohort; about 40 s per cohort for the others.
