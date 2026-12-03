# Stage 3f revision: actor time, Sionna time and local-learner time, with separate feasibility verdicts

**Questions.**

1. How much time does the actor itself need?
2. How much time does Sionna need?
3. How much time does a genuinely local batched learner need?

Scheduling feasibility and continuous-learning feasibility are then judged separately.

**Scope.** X-C is the main subject because it is the only architecture with a site-local update. R is the fast-actor
comparison. The other architectures appear with their actual measurement status.

**Run conditions.** Slurm job 17473747; NVIDIA RTX 6000 Ada (48 GB); 4 allocated Xeon Platinum 8462Y+ cores; torch 2.13.
Measured 2026-11-25, 13:56–14:31 MST, one measurement at a time on an otherwise idle GPU (except the deliberate
contention runs). The Stage 3f report, fixtures and harness are preserved unchanged.

**Labels used throughout.**

* **SITE-LOCAL:** single three-cell site wall time.
* **SIMULATION:** Sionna wall time to generate simulated air time.
* **CENTRALIZED:** pooled 21-cell training from earlier reports.
* **PROJECTION:** arithmetic, not a measurement.

**Convention.** In simulation there is one pooled model per architecture; in deployment, seven independently adapting
three-cell models.

## 0. Verdicts in brief

| Question | X-C | R |
|---|---|---|
| Does **actor inference** fit the 0.5 ms site slot? | **No.** Best exact actor: 29.3 ms for 3 cells in sequence (12.1 ms per cell), about 60× over | **No, but closest.** 4.14 ms for 3 cells (1.39 ms per cell), about 8× over. A single cell alone is 2.8× over |
| Does the **complete site scheduler** fit the 0.5 ms slot? | **No.** 152 ms p50 / 181 ms p99, about 300× over | **No.** 129 ms p50 / 160 ms p99, about 260× over |
| Does either fit the 0.1 ms planning target? | No | No |
| **A.** Can the learner process every eligible slot without a growing backlog? | **No.** At most 1.4 slots/s isolated and 0.71 under contention, against 2,000/s | Not applicable: no site-local learner (blocker in §6) |
| **B.** Sustainable sampled learning? | **0.035 %** of slots, policy refresh every 22.6 s (16-slot batch) to about 6 min (256-slot batch, projected), 100 % scheduler deadline misses | Not applicable |
| **C.** Has sampled learning improved scheduling after a traffic/channel shift? | **UNTESTED.** No fresh closed-loop evaluation against a frozen policy was run | Not applicable |

What dominates each boundary:

* **Actor only:** X's data-dependent goal/bundle rounds. R's graph actor is about 1.4 ms per cell.
* **Full scheduler:** grant construction (MU-MIMO transmitter freeze, 60–68 ms per slot) and the host→device transfer
  of the published report and cell state (20 ms shared, 54 ms per cell). The actor is 5 ms (R) or 34 ms (X) of a
  129–152 ms slot.
* **Sionna:** 16–20 s per world TTI at 18 PRB and 46 s at 273 PRB, for 0.5 ms of air time. That is about 32,000× and
  about 92,000× slower than real time.
* **Local learner:** linear in experience, at about 0.72 s per site slot. Larger batches do not amortize anything.

## 1. Pure actor inference (SITE-LOCAL; `site_bench/rev2/actor_timer.py`)

**Boundary.** It starts from a fully prepared, device-resident local observation plus X public aux, and ends when the
actor's complete discrete decision is ready on the device.

* For X this is the whole decision: encoder, up to 4 goal rounds (goal selection including STOP, bundle proposal and
  selection), the 8 residual ADD/STOP rounds, and the allocation.
* For R: encoder, 8 stages, STOP, and the allocation.
* The optimized runners include the single internal device→host read their algorithm needs.
* Excluded: Sionna, host preparation, transfers, legality/HARQ, grant construction, learner and queueing.

**Timing method.** Each call uses `torch.cuda.synchronize()`, a CUDA event pair and `perf_counter`. Event time and wall
time agree within 0.02 ms in every row, so there are no hidden CPU-driven gaps outside the stream.

**Inputs.** 96 unique observations (32 site slots × 3 cells) from the X-C behaviour capture:

* per cell: 30 timed trials each, 2,880 samples;
* three cells in sequence: 32 unique slots × 20 trials, 640 samples, measured directly.

**Same across every paired row:** checkpoint (X: `cand_b0`; R: `r/segment-0/cohort_001`), observations and hardware.
Each implementation runs in its own process and source tree.

**Verification:**

* Optimized decisions are bit-identical to the reference greedy decisions on 96/96 observations, for X fast, X graph,
  R fast and R graph. The digest covers allocation, actions, goals and bundles.
* 0 fallbacks.
* Graph replays counted during timing: X 9,600 = 2 per call; R 4,800 = 1 per call.
* Sources:
  * X optimized: `~/ORAN_X_Inference_Optimization/src/oran_scheduler/rl/portfolio/x_fast.py` (`XCompletionBundleActorFast`, `XCudaGraphGreedy`).
  * R optimized: `~/ORAN_R_Inference_Optimization/src/oran_scheduler/rl/phase6_r_fast.py` (`RRelationalActorFast`, `RCudaGraphGreedy`).
  * References: the X-credit tree and the RWT teacher tree.

### 1a. Per cell (p50 / p95 / p99, ms)

Unique observations: 71 busy (all of which serve a goal under greedy X), 25 structural-empty, 0 STOP-empty.

| Actor | Decoder | All cells | Busy (71) | Structural-empty (25) | Goal-serving |
|---|---|---:|---:|---:|---:|
| X-C reference | sampled (behaviour) | 21.9 / 44.4 / 45.7 | 29.0 / 44.6 / 45.8 | 14.3 / 14.4 / 14.5 | 35.0 / 44.6 / 45.8 (63 obs) |
| X-C reference | greedy (deployment) | 34.8 / 41.1 / 41.4 | 36.9 / 41.2 / 41.4 | 12.5 / 12.7 / 12.7 | = busy (71) |
| X-C fast eager | greedy | 19.4 / 22.1 / 22.3 | 19.6 / 22.2 / 22.3 | 9.4 / 9.5 / 9.5 | = busy |
| **X-C CUDA graph** | greedy | **12.1** / 14.7 / 14.9 | 12.3 / 14.8 / 14.9 | 2.3 / 2.4 / 2.4 | = busy |
| R reference | greedy | 9.10 / 9.49 / 9.55 | 9.26 / 9.50 / 9.57 | 8.78 / 8.87 / 8.96 | — |
| R fast eager | greedy | 5.62 / 5.71 / 5.74 | 5.65 | 5.53 | — |
| **R CUDA graph** | greedy | **1.39** / 1.46 / 1.46 | 1.43 / 1.46 / 1.46 | 1.34 / 1.34 / 1.34 | — |

### 1b. Three cells of one site, sequential, measured directly (p50 / p95 / p99, ms)

Unique slots: 26 busy, 6 structural-empty.

| Actor | All slots | Busy slots | Structural-empty slots |
|---|---:|---:|---:|
| X-C reference, sampled | 70.5 / 132.1 / 133.2 | 86.3 / 132.2 / 133.2 | 42.8 / 43.0 / 43.1 |
| X-C reference, greedy | 88.5 / 121.4 / 123.9 | 109.8 / 121.5 / 123.9 | 37.5 / 37.7 / 37.9 |
| X-C fast, greedy | 51.0 / 65.1 / 66.5 | 58.2 / 65.2 / 66.5 | 28.0 / 28.2 / 28.2 |
| **X-C graph, greedy** | **29.3** / 43.0 / 44.4 | 36.4 / 43.1 / 44.4 | 6.8 / 6.9 / 7.0 |
| R reference | 27.2 / 28.2 / 28.3 | 27.4 / 28.2 / 28.3 | 26.3 / 26.4 / 26.5 |
| **R graph** | **4.14** / 4.31 / 4.32 | 4.16 / 4.31 / 4.32 | 3.95 / 3.96 / 3.97 |

**Batched three-cell latency: NOT IMPLEMENTED.** Every actor and runner takes one cell observation of fixed shape
[10, …] per call, so no batched figure exists. Sequential totals are not divided by three.

**Verdict, actor alone:**

* X-C does not fit at either deadline. Its busy-cell cost is dominated by the data-dependent goal/bundle rounds.
* R does not fit three cells either (4.1 ms against 0.5 ms). One R cell, at 1.40 ms, is 2.8× over the site slot.
* Earlier optimization work put R's exact-kernel floor at about 1.28 ms per cell.

## 2. Full site scheduling (SITE-LOCAL; `site_bench/rev2/e2e_site.py`)

**Boundary.** It starts when the host observation arrives (the cell's public state and the published report in host
memory) and ends when the third cell's usable grant is on the host: allocation plus frozen MU-MIMO transmit plan.

**Run types:**

* *Primary* runs have no stage synchronisation; those totals are what the report quotes.
* *Attribution* runs add a synchronisation between stages and are separate runs. Their totals agree with the primary
  runs to within 1–2 %.

**Service only.** Inputs are present at slot start and slots are processed back to back, so there is no queueing.
Queueing appears in §5.

**Size.** 32 unique slots × 3 timed reps = 96 slot samples per configuration, plus 1 warm-up pass.

**Exactness:**

* The explicit pipeline reproduces 96/96 recorded behaviour decisions (sampled X-C reference).
* The graph and graph + shared-report schedulers produce grants identical to the greedy reference on 96/96 cells, for
  X and for R.

| Site scheduler (3 cells) | Total p50 / p95 / p99 (ms) | transfer_in | prep | actor | legality/HARQ | grant | output | unattributed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X-C reference, sampled (Stage 3f path) | 253.5 / 326.0 / 333.3 | 53.7 | 7.0 | 92.3 | 14.7 | 70.4 | 2.0 | ≈13 |
| X-C reference, greedy | 267.2 / 317.8 / 319.1 | 53.6 | 7.1 | 103.7 | 14.0 | 64.7 | 1.9 | ≈22 |
| X-C graph, greedy | 187.1 / 214.8 / 215.5 | 54.0 | 6.7 | 33.7 | 13.4 | 59.1 | 1.8 | ≈18 |
| **X-C graph, greedy, shared report** | **152.3** / 180.1 / **180.9** | 20.2 | 6.5 | 34.2 | 13.5 | 60.3 | 1.8 | ≈18 |
| R reference, greedy | 202.7 / 238.0 / 238.6 | 54.1 | 4.9 | 35.8 | 15.5 | 75.5 | 2.2 | ≈15 |
| R graph, greedy | 163.6 / 193.8 / 194.4 | 54.0 | 4.6 | 5.0 | 14.6 | 67.6 | 2.1 | ≈16 |
| **R graph, greedy, shared report** | **129.1** / 159.3 / **160.3** | 20.0 | 4.4 | 5.1 | 14.7 | 67.8 | 2.1 | ≈15 |

Stage columns are means in ms per slot from the attribution runs. "Unattributed" is Python control flow between
stages. All values are also in `SITE3_REV2_TIMING.csv`.

**What the stages are:**

* `transfer_in`: the 21-cell published report and the cell state moved host→device. This is per cell, or once per slot
  with the shared report.
* `grant`: `freeze_transmitter_from_report`, i.e. MU-MIMO precoders, layers and MCS.
* `legality`: the HARQ retry merge plus trace, identity and legality checks.

**Verdict, complete scheduler:** neither X-C nor R fits 0.5 ms (or 0.1 ms). Even with a zero-time actor, R's
non-actor stages (about 124 ms) would be about 250× over. The next exact gains lie outside the actor:

1. a vectorised/compiled transmitter freeze;
2. transferring only the site's own report rows rather than the 21-cell report;
3. removing the per-call validations from the deployed path.

## 3. Sionna simulation (SIMULATION; `site_bench/rev2/sionna_time.py`)

**Scope.** All 21 cells active, 40 UEs per cell, 18 RBGs. Components are timed with CUDA-synchronised exclusive timers.
Scheduler-side work inside `policy_step` (policy inputs, 21-cell actor + bridge) is timed separately and **excluded**.

**18-PRB replay.** The captured cohort world is rebuilt and the **recorded legal X actions** are replayed through the
unchanged bridge and world, with no network evaluation. World feedback (all 21 cells' reward/cost rows and per-UE
ACK/deadline feedback) equals the recording on **16/16 TTIs**, bitwise.

**273-PRB check.** It uses the **unchanged X-C weights** (policy mode, 4 TTIs). It is paired with an 18-PRB policy-mode
run of the same 4 TTIs.

| Wall seconds per world TTI (0.5 ms of air time) | 18-PRB replay (16 TTIs) | 18-PRB policy (4) | 273-PRB policy (4) |
|---|---:|---:|---:|
| **Simulation, mean** | **16.2** | 19.9 | **46.0** |
| Ordinary TTI / CSI-report TTI | 5.7 / 26.7 | 6.3–8.8 / 31.9–32.6 | 32.9–34.7 / 57.6–58.7 |
| ↳ Sionna UMa CIR generation | 10.62 | 13.17 | 13.51 |
| ↳ CIR → OFDM response | 0.17 | 0.26 | 3.02 |
| ↳ CSI report build (measurement error, SVD) | 3.27 | 3.73 | 3.73 |
| ↳ interference-coupled SINR decode | 1.26 | 1.65 | **24.52** |
| ↳ link abstraction (TBLER / ACK draw) | 0.50 | 0.76 | 0.84 |
| ↳ packet / HARQ / deadline advance | 0.26 | 0.25 | 0.26 |
| Excluded: scheduler side for 21 cells (actor + bridge) | 0.65 | 0.87 + 0.73 actor | 0.88 + 0.76 actor |
| World setup (one-off) | 3.0 | — | — |
| Cells granted per TTI (site cells) | 21 (3) while traffic is injected; 0 in the last 3 drain TTIs | 21 (3) | 21 (3) |
| Peak GPU memory | 671 MiB | 669 MiB | 671 MiB |
| Wall time per second of air time | about 32,000 s | about 40,000 s | about 92,000 s |

**273 PRB.** The geometry is 18 RBGs of 16 PRBs (192 subcarriers), with a short final RBG of 1 PRB (12 subcarriers).
Actor, bridge, grant freeze, decode and packet world all ran with the unchanged weights and **no incompatibility**:
every cell received grants. At full band the cost moves from channel generation to decoding (15×).

**Total capture time.** Stage 3f capture plus this revision's capture: 16 cohorts × 16 TTIs = 256 world TTIs = **128 ms
of simulated air time**. Generating them took about 17.2 s per TTI (about 4.7 min per cohort), roughly **75 min of
wall clock**. That data is what the 256-slot learner point consumes.

## 4. Pure local training: batch-size curve (SITE-LOCAL; `site_bench/rev2/learn_batch.py`)

**Data.** Mature, closed three-cell site cohorts, all generated under **one behaviour-policy version** (the `cand_b0`
snapshot, with no update between cohorts), with first-ACK credit `I[t,c] = D[t+1, c]`.

**Excluded:** Sionna, rollouts, scheduling inference and ACK waiting. Disk load is also excluded and reported apart
(10.3 s for 16 cohorts).

**Included:** staging (site filtering), credit and baselines, behaviour-likelihood replay check, PPO forward/backward,
gradient clipping and optimizer steps (the mandatory part); the surrogate-gradient / sign-flip diagnostics (reported
separately); and weight publication.

**Variant (a), vectorising the SAME update: NOT MEASURED.** The X-C PPO replays every recorded decision with the
data-dependent X actor, one decision at a time. No exact batched replay exists in the source (Stage 3e: keep the
reference).

**Variant (b), more experience per update:** a training-policy variant using the source's native `block_loo` mode.
K cohorts are collected under the unchanged actor, with leave-one-out credit baselines and one pooled PPO update.

| Config | Unique site slots in update | Cell records | Genuine components | Epochs / accepted steps | Update total | Mandatory | Diagnostics | Publish | Unique slots/s | Share of 2,000-slot/s stream | Time to new weights* | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window (Stage 3f baseline; reproduces actor sha `e59a1cc5…`) | 16 | 48 | 355 | 2 / 2 | **11.60 s** | 9.15 s | 2.44 s | 3 ms | 1.38 | 0.069 % | 11.6 s | 72 MiB |
| block_loo K=2 | 32 | 96 | 738 | 2 / 2 | 22.89 s | 18.21 s | 4.67 s | 3 ms | 1.40 | 0.070 % | 22.9 s | 72 MiB |
| block_loo K=4 | 64 | 192 | 1,482 | 2 / 2 | 45.77 s | 36.60 s | 9.16 s | 3 ms | 1.40 | 0.070 % | 45.8 s | 72 MiB |
| block_loo K=16 | 256 | 768 | 5,936 | 2 / 2 | **180.38 s** | 144.83 s | 35.52 s | 3 ms | 1.42 | 0.071 % | 180.4 s | 72 MiB (2.4 GiB host) |

\* Measured from the moment the last slot's feedback is mature.

**Counts and data hygiene:**

* Each update uses 1 microbatch (the whole batch) and 2 epochs, so 2 optimizer steps, every one accepted.
* All slots are distinct; nothing is duplicated, so no row is a microbenchmark.
* The window config also consumed 16 earlier slots to fill its baseline window (32 consumed, 16 trained).

**Finding.** Cost is linear in experience: about 0.72 s per site slot, or 0.24 s per cell record. Throughput is flat at
about 1.4 unique slots/s, so a larger batch only delays the weights.

**Coverage per batch** (`training_coverage.json`; timely deliveries per cell × QoS class):

* 16-slot window: class 2 is absent in cells 1 and 2.
* 64-slot block: class 2 is absent in cell 1.
* 256-slot block: all 9 cell × class combinations are represented.

**Other architectures: blocked, so local training time is left unmeasured** (see §6).

## 5. Continuous learning under contention, X-C (SITE-LOCAL; `site_bench/rev2/concurrent2.py`)

**Scheduler.** The best exact site scheduler from §2: X-C graph, greedy, shared report. Site slots arrive on an
**independent 0.5 ms clock**. The service discipline is newest-first: when free, the scheduler serves the newest
arrival and drops every older unserved slot as stale. Each drop counts as a deadline miss.

**Learner.** A separate process (`OMP_NUM_THREADS=1`) runs genuine X-C updates and publishes weights atomically. The
scheduler loads them in place between slots, and the graph runner reads the updated weights.

**Same 4 cores and the same GPU throughout.** Training data are mature captured site cohorts standing in for the live
stream; the live scheduler cannot generate Sionna feedback in real time.

| Run | Window | Arrived | Served | Dropped (stale) | Outstanding at end | Served ≤ 0.5 ms | Grant latency p50 / p95 / p99 | Actor per slot p50 / p99 | Learner updates (wall, isolated) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Scheduler only | 60.1 s | 120,164 | 461 | 119,368 | 335 | 0 | 154.0 / 181.7 / 182.9 ms | 36.4 / 55.4 ms | — |
| + learner, 16-slot window ×2 | 57.2 s | 114,381 | 243 | 113,767 | 371 | 0 | 186.9 / 396.2 / 409.2 ms | 33.2 / 57.4 ms | 2 genuine, accepted: 22.53 s and 22.58 s (11.60 s); same actor sha as isolated |
| + learner, 64-slot block ×1 | 98.5 s | 197,005 | 351 | 196,349 | 305 | 0 | 332.0 / 397.4 / 403.7 ms | 34.7 / 57.3 ms | 1 genuine, accepted: 91.10 s (45.77 s); same actor sha `37375b22…` as isolated |

**Interpretation:**

* **Queueing delay** stays at most 0.5 ms because the drop policy bounds it. Latency is therefore service time.
* **Actor time** is unchanged under contention.
* **The rest of the grant path slows** by 1.2× (p50, intermittent learner) to 2.2× (continuous learner).
* **Learner updates slow** by 1.94–1.99×.
* **Weight handoff:** loads take 11–20 ms and are picked up 35–95 ms after publication.
* **Selected for training:** 32 slots (two 16-slot updates) and 64 slots respectively, from the captured stand-in
  stream, against 114,381 and 197,005 arrivals.

### A. Can the learner process every eligible slot without a growing backlog?

**No.** The learner's capacity is 1.4 slots/s isolated, and 16/22.6 = 0.71 slots/s with the scheduler running.
Arrivals are 2,000 slots/s. A learner that keeps every slot builds backlog at about 1,999 slots/s. Keeping up would
need about 1,400× (isolated) to about 2,800× (contended) more learner throughput.

### B. Deliberate sampling: what is sustainable?

The X-C PPO must train on data generated by the **current** policy version: its behaviour-likelihood check rejects
data from any other version. So each cycle is:

1. collect N fresh slots under version v (N × 0.5 ms, plus 1 TTI of first-ACK maturity);
2. update (U seconds), then publish and load (0.1 s).

Every slot that arrives during the update was generated by v, which is stale once v+1 is published, so it is
dropped.

| Batch N | Update U under contention | Refresh cadence | Fraction of slots used | Sample age when the weights go live (newest / oldest) | Coverage | Policy-version lag | Scheduler misses |
|---:|---:|---:|---:|---:|---|---|---:|
| 16 (measured) | 22.6 s | about 22.7 s | **0.035 %** | 22.6 s / 22.6 s + 8.5 ms | 3/3 cells; QoS class 2 missing in 2 of 3 cells | 1 version, for the whole update; pickup 76–95 ms after publication | 100 % (0 of 114,381 within 0.5 ms) |
| 64 (measured) | 91.1 s | about 91.2 s | **0.035 %** | 91.1 s / 91.1 s + 32.5 ms | class 2 missing in cell 1 | 1 version; pickup 35 ms | 100 % |
| 256 (PROJECTION: isolated 180.4 s × the measured 1.99× contention factor) | ≈ 359 s | ≈ 6 min | ≈ 0.036 % | ≈ 6 min | all 9 cell × class combinations | 1 version | 100 % (scheduler unchanged) |

Feedback maturity is first-ACK credit at lag `ack_delay − 1` = 1 TTI. The 16 TTIs of a cohort include its own drain,
so the deadline/ACK drain is complete when the cohort closes.

**Sustainable:** about **0.035 % of slots**, with a policy refresh every **23 s** (thin QoS coverage) to **about 6 min**
(full coverage). The scheduler misses every deadline throughout.

### C. Has the sampled learner improved scheduling after a traffic/channel shift?

**UNTESTED.** No fresh closed-loop evaluation against a frozen policy after a shift was run. The updates above are
genuine and accepted, but they show nothing about scheduling quality.

## 6. Verdict per architecture

Actor-only figures for T, W and S are **earlier measurements on different observations (unpaired)**, from their
inference-optimization reports. Full-scheduler figures for T, W, S and X-A are the Stage 3f reference grant path on
this fixture (observation replay).

| Arch | Actor only, per cell (exact best) | Actor fits 0.5 ms site slot? | Full site scheduler | Scheduler fits? | Site-local training time | Continuous site learning | Blocker / status |
|---|---|---|---|---|---|---|---|
| **X-C** | 12.1 ms graph; 29.3 ms for 3 cells (measured) | No (60×) | 152 ms (best exact, measured) | No (300×) | **11.6 s per 16 slots, linear; 1.4 slots/s (measured)** | Sampled only: 0.035 %, 23 s–6 min refresh; improvement UNTESTED | Data-dependent goal rounds; grant freeze; per-decision PPO replay |
| **R** | 1.40 ms graph; 4.14 ms for 3 cells (measured) | No (8×; 2.8× for one cell) | 129 ms (best exact, measured) | No (260×) | **Unmeasured (blocked)** | Blocked | Learning needs a 21-cell PublicWorldFrame critic and an advantage averaged over 21 cells (`freeze_prefix_batch`) |
| **T** | 1.41 ms graph (earlier, unpaired) | No for 3 cells (sequential would be about 4.2 ms, PROJECTION) | 213 ms reference (Stage 3f) | No | Unmeasured (blocked) | Blocked | Same as R |
| **W** | 2.32 ms graph (earlier, unpaired) | No | 353 ms reference (Stage 3f) | No | Unmeasured (blocked) | Blocked | One world-scalar advantage per TTI from all 21 cells' costs; 21-cell critic |
| **S** | 2.72 ms graph (earlier, unpaired) | No | 248 ms reference (Stage 3f) | No | Unmeasured (blocked) | Blocked, and **not live-observable** | World-Q over the 21-cell joint allocation; matched ADD/STOP labels come from simulated counterfactual branches |
| **X-A** | Same actor class as X-C (the X graph runner applies), not timed on X-A weights | No (expected as X-C) | 251 ms reference (Stage 3f) | No | Unmeasured (blocked) | Blocked | 21-cell X prefix critic; advantage over 21 cells |

**Earlier CENTRALIZED learner times per cohort** (pooled 21-cell simulation; not site figures):

* X-C: about 5.8 s
* X-A: 22.6 s (graph)
* R/T: about 96 s autonomous
* W: 97 s
* S: 3.31× faster than its reference

**Aggregate deployment compute.** Seven sites × the site-local figures above, on seven site computers. This is
**PROJECTION**, not measured, and is not added to centralized time.

## 7. Provenance

| Item | Value |
|---|---|
| X tree (reference X, bridge, world) | `~/ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated`, fingerprint `0a4f8f8c5ed6…cba04e` |
| X optimized actor | `~/ORAN_X_Inference_Optimization/…/x_fast.py`. Its dependencies (`x_actor`, `x_bundles`, `phase6_r_actor`, `common`) are byte-identical to the X tree's |
| R reference / optimized | `~/ORAN_RWT_Teacher_Optimization` (`2c0f46ea…`) / `~/ORAN_R_Inference_Optimization/…/phase6_r_fast.py` (`phase6_r_actor`, `common` byte-identical) |
| Checkpoints | X-C: `oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/cand_b0/checkpoint.pt`; R: `oran-rwt-long-15cells-20261119T211737Z/r/segment-0/cohort_001.pt` |
| Fixtures (node-local `$SP`) | `site3_fixture` (cohorts 12–13 + scheduling inputs + `actor_obs.pt`); `site3_fixture_block` (cohorts 14–27, trajectories only) |
| Cohort seeds | `seed + 1009·index`, indices 12–27; the reserved X confirmation seeds were not used. No training campaign was submitted |
| Results | `site_bench/runs/rev2/*.json`, `SITE3_REV2_TIMING.csv` (74 rows), `training_coverage.json` |
| Tests | `tests/test_site3_rev2.py` + `tests/test_site3_boundary.py`: **18/18 pass**, including the live boundary test |
| Harness sha256 | listed in `SITE3_HANDOFF.md` §Revision |
