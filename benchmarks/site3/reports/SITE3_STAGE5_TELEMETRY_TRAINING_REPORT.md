# Stage 5 (measurement): site telemetry volume and pure training time per architecture

**Run conditions.** 2026-11-28, notch447, Slurm job 17546513, one NVIDIA RTX 6000 Ada (4 cores). This is a measurement
pass only: no redesign, no new Slurm job, no Sionna generation. The extra adaptation seeds and full campaigns are parked.

**Inputs.** Saved Stage 3f/4a fixtures (captured X-C behaviour cohorts with indices 12–15: 21 active cells, 40
UEs/cell, 18 PRB), the `cand_b0` and `ref_b0` X checkpoints, the frozen X tree (`0a4f8f8c…`) and the validated X
training tree (graph critic).

**Labels.** **M** = measured now; **R** = recovered measurement from an earlier validated report (same GPU model,
notch447); **E** = extrapolation; **—** = unavailable.

## 1. Site telemetry for a valid X-C update

**What the X-C learner actually reads** (traced from `x_credit.py`, `prefix_training.prefix_ppo_epochs`, `replay.py`):

| Level | Fields | Measured bytes (torch-serialised) |
|---|---|---:|
| Per cell decision | actor observation (RObservation: UE, packet, history, edge, **pair [18,10,10,4]**, RBG, global, validity, ranks, candidate ids) | 44,540 |
| | X public aux (raw prefix bytes [10,4], nominal bytes [10,18]) | 2,789 |
| | recorded actions: goal [4], bundle [4], residual [8,18] | 3,233 |
| | trainer integrity checks: proposals, goal masks [4,41], legal masks [8,18,11], genuine components, allocation, candidate ids | 5,789 |
| | behaviour log-probs `old_components` [16], `genuine` [16], policy/dual version, forced-retry ids | 1,893 |
| Per slot | the site's mature reward/cost rows [3,44] and per-UE timely/expired bytes [3,2,40] (complete at cohort close) | 4,773 |
| Per batch | the site's dual-price rows [3,43], initialization feedback, behaviour version, cohort id | 3,941 |

**Simulator-only, or not read by X-C, in the saved fixtures (dropped from the payload):**

* `full_public`: 40-UE causal tensors, **512,700 B per decision**.
* 21-cell public frames: **172.1 MB per 16-slot batch**.
* Remote cells' feedback rows (22.6 KB per slot) and remote cells' decisions.
* Trace copies of log-probabilities/logits (1.6 KB per decision).
* Raw CSI reports, which are not needed: the observation already encodes them.

The site's raw records in the fixture are 27.5 MB per 16 slots, and the full cohort file is 363 MB.

**Sufficiency proven bitwise** (`site_bench/s5/verify_payload_update.py`). Trajectories were rebuilt from the payload
only, with `full_public` absent, no frames and remote rows set to zero:

* the **16-slot window update reproduces the validated actor sha `e59a1cc5…`** (2/2 epochs accepted);
* the **64-slot block update reproduces `37375b22…`**.

**Measured sizes and rates:**

| Quantity | Value | Label |
|---|---:|---|
| **16-slot site batch** (48 cell decisions) | **2,540,469 B = 2.42 MiB** (range 2,540,469–2,542,133 over cohorts 12–15) | M |
| **64-slot site batch** (192 decisions) | **10,184,015 B = 9.71 MiB** | M |
| Per site slot (16-slot batch minus metadata, ÷ 16) | 158.5 KB (3 cell decisions + feedback) | M |
| zlib-6 compressed 16-slot batch | 375,055 B (6.8×), 30 ms | M |
| Serialize / deserialize, 16-slot batch | 25 ms / 28 ms | M |
| **Every slot logged, 60 s** (120,000 slots) | **1.90 × 10¹⁰ B = 17.7 GiB per minute** (317 MB/s); compressed ≈ 2.6 GiB/min | E (linear in slots; payload size is shape-fixed) |
| **One selected batch per minute** | **2.42 MiB per minute (16-slot)** or **9.71 MiB per minute (64-slot)** | M |

**Mix used for extrapolation (cohorts 12–15):**

* 33–37 of 48 cell decisions busy (≈ 73 %), the rest empty.
* CSI reports refresh every 2 slots (7 distinct report TTIs per 16-slot cohort).
* The payload size does not depend on the mix: fixed tensor shapes, ≤ 1.7 KB variation from proposals.
* Pure drain slots, which carry no new arrivals, are included as recorded.

## 2. Pure training time

**Common rules.** Times are synchronized wall time on one RTX 6000 Ada. They **exclude** data loading, telemetry
serialization, teacher/counterfactual generation and Sionna, each of which is listed separately where known. Fresh
experience is counted once; no repeated records are used.

| Arch | Scope | Input | Slots / cells / records | Learnable choices | Optimizer steps | Mandatory (s) | Diagnostics (s) | **Full update (s)** | Peak mem | Label |
|---|---|---|---|---:|---|---:|---:|---:|---|---|
| **X-C** | site-local | real (captured) | 16 / 3 / 48 | 355 | 2 PPO (2/2 accepted) | 9.15 (orig) / **7.93 (exact prefetch)** | 2.44 / 2.21 | **11.60 / 10.15** | 72 / 200 MiB GPU | R (Stage 3f rev, Stage 4a) |
| X-C | site-local | real | 64 / 3 / 192 | 1,482 | 2 (block_loo pooled) | 36.5 / **32.0** | 8.9 / 8.9 | **45.8 / 41.0** | 72 / 200 MiB | R |
| X-C | site-local | real | 256 / 3 / 768 | 5,936 | 2 | 145.5 / **127.3** | 35.5 / 36.2 | **181.0 / 163.6** | 72 / 201 MiB; 2.4 GiB host | R |
| X-C | site-local, **under contention** with the scheduler | real | 16 / 3 / 48 | 355 | 2 | 15.2 | 4.5 | **19.7** (exact prefetch; 22.5 orig) | — | R (Stage 4a/rev) |
| X-C | **central** (21-cell credit) | real | 16 / 21 / 336 | 2,607 | 2 PPO | 65.1 | 16.1 | **81.2** | 72 MiB | **M** |
| X-A | **central** (21-cell prefix critic + PPO) | real data, X-C behaviour (compute benchmark: X-A rule, `cand_b0` actor, trained `ref_b0` critic) | 16 / 21 / 336 | 2,607 | 2 PPO (2/2) + critic fit (2 epochs) + critic freeze | 359.5 (freeze 11.6, **critic fit 282.0**, PPO 65.9) | — | **359.5** | 402 MiB | **M** (graph critic, bitwise to reference) |
| X-A | central, campaign scale | real | 16 / 2 active / 32 | 122 prefixes | 2 PPO + fit | 22.6 (graph; 70.8 ref) | — | 22.6 | 419 MiB | R |
| R | central, 15-cell campaign cohort | real | 16 / 15 / — | — | 4 PPO epochs + 4 critic-fit epochs | PPO 40.6 + shared fit 49.9 + freeze 4.8 ≈ **95.3** | probes 7 | ≈ 95.3 (+ teacher episodes in warm phase) | 10.0 GB (with CIR cache) | R (RT report) |
| T | central, 15-cell | real | 16 / 15 / — | — | same rule as R | fit 55.1 + freeze 5.3 + PPO (not reported separately) **> 60.4** | — | > 60.4 | — | R (partial) |
| W | central, 15-cell | real | 16 / 15 / 240 snapshots | 18 RBG × 1,013 groups each | 4 V-MPO epochs + critic + dual steps | **26.0** (actor update); imitation 16.2 per teacher episode | — | 26.0 (+16.2 per teacher episode) | **30.3 GB** | R (W report) |
| S | central world update | real (R1 cohort-4 fixture, A100-captured, replayed on RTX 6000 Ada) | 64 transitions, 32 matched ADD/STOP contrasts | — | 128-step Retrace sweep + 8 world-MPO updates | **856.6** (graph + reuse; 2,832 ref) | — | 856.6 (branch generation excluded) | — | R (S report) |

**Comparison flags:**

* R/T use 4 PPO epochs plus a critic fit (and teacher imitation in the warm phase); X uses 2.
* W's unit is one V-MPO update over 240 per-cell snapshots, with a world-scalar advantage.
* S's unit is one world update over 64 transitions, and it needs simulated branch pairs.
* The central R/T/W numbers are from a 15-cell campaign, not 21 cells.
* X-A's 2-cell campaign figure and its 21-cell figure differ mainly through the critic fit (about 9× more records).
* No 21-cell timing has been divided by 7.

**Separately listed costs:**

* Data loading: 0.74–0.76 s per cohort file (363 MB). The payload path takes 28 ms.
* Telemetry serialization: 25 ms per 16-slot batch.
* Teacher generation: R/W warm phase, 4 teacher episodes per cohort; that is collection, not learning.
* Counterfactual branch generation: S; Sionna, not measured here.
* Sionna: 16.2 s per 0.5 ms world TTI (Stage 3f rev). It belongs to simulation, not deployment.

**Three-cell training time is unmeasured** for R, T, W, S and X-A. No local variant exists, and nothing was synthesised.

## 3. Decision table (one dedicated learner, 60-second refresh)

| Arch | Bytes for one valid update | Fresh site slots used | Pure training time | Fits a 60 s cycle? Time left for collection, transport, queueing, activation | Largest measured cost / missing site input |
|---|---|---:|---|---|---|
| **X-C** | **2.42 MiB** (M; reproduction-verified) | 16 | **10.15 s** (exact prefetch; 11.6 orig), M/R | **Yes: about 49.9 s left** (about 40 s under measured contention, 19.7 s update). Collection = 8 ms air + cohort drain; transport ≈ 2.4 MiB; weight load 13–20 ms | per-decision sequential PPO replay (about 0.21 s per record) |
| X-C | **9.71 MiB** (M; verified) | 64 | **41.0 s** (45.8 orig), R | **Yes, isolated: about 19 s left. No under contention** (91 s) | same; linear in records |
| X-C | ≈ 38.8 MiB (E, 4× the 64-slot batch) | 256 | 163.6 s, R | **No** (−104 s) | same |
| X-A | site-local: **—** (no local variant). Central native input: **189.8 MB per 16 slots** (17.7 MB decisions/feedback + 172.1 MB 21-cell frames), M (not reproduction-verified) | — (central: 16 world slots) | site: **—**. Central 21-cell: **359.5 s** (M) | site: unavailable. Central: **No** | **missing site input:** the 21-cell prefix critic needs all 21 cells' public frames and returns; the advantage is averaged over 21 cells. Largest cost: the critic fit, 282 s |
| R | **—** | — | site: **—**. Central 15-cell: ≈ 95.3 s (R) | site: unavailable. Central: No | **missing:** 21-cell PublicWorldFrame critic + 21-cell mean advantage; critic fit about 50 s |
| T | **—** | — | site: **—**. Central: > 60.4 s (R, partial) | site: unavailable. Central: No | as R (+ subset selector) |
| W | **—** | — | site: **—**. Central 15-cell: 26.0 s per actor update (R) | site: unavailable. Central update alone: yes, about 34 s left, but 30.3 GB peak and teacher episodes outside the cycle | **missing:** one world-scalar advantage per TTI from all cells' costs; a full-pool critic |
| S | **—** | — | site: **—**. Central: 856.6 s per world update (R) | site: unavailable. Central: **No** | **missing:** matched ADD/STOP counterfactual branches (simulator-only; a live site cannot observe both); world-Q over the 21-cell joint allocation |

**Reading the table:**

* Only X-C has a measured site-local update. A 16-slot batch fits comfortably in a 60 s refresh cycle with one dedicated
  learner; a 64-slot batch fits only without scheduler contention.
* Uploading one selected batch per minute costs 2.4–9.7 MiB. Logging every slot would be about 17.7 GiB per minute.
* Each refresh still trains on only 16–64 of the 120,000 slots per minute (0.013–0.053 %).
* All other learners are measured only in their central native form, and each is blocked by an identified missing site
  input.

## 4. Artifacts and commands

* Payloads and sizes: `site_bench/runs/s5/payload/` (`payload_cohort{12..15}.pt`, `payload_sizes.json`,
  `verify.jsonl`, `xa_central_input_bytes.json`).
* Central timings: `site_bench/runs/s5/central_xc_21cells.json`, `central_xa_21cells_graph.json`.
* Code: `site_bench/s5/telemetry_payload.py`, `verify_payload_update.py`, `central_x_timing.py`.

```bash
cd ~/ORAN_Site3_Deployment_Benchmark; PY=~/miniconda3/envs/oran_scheduler/bin/python; SP=<scratchpad>; export CUBLAS_WORKSPACE_CONFIG=:4096:8
$PY site_bench/s5/telemetry_payload.py --fixtures $SP/site3_fixture $SP/site3_fixture_block --out site_bench/runs/s5/payload
$PY site_bench/s5/verify_payload_update.py window site_bench/runs/s5/payload $SP/site3_fixture/cohort0_trajectory.pt <cand_b0 checkpoint>
$PY site_bench/s5/verify_payload_update.py block  site_bench/runs/s5/payload $SP/site3_fixture/cohort0_trajectory.pt <cand_b0 checkpoint>
$PY site_bench/s5/central_x_timing.py --tree ~/ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated --mode xc --fixture $SP/site3_fixture --out site_bench/runs/s5/central_xc_21cells.json
ORAN_RT_CRITIC_IMPL=graph $PY site_bench/s5/central_x_timing.py --tree ~/ORAN_X_Training_Optimization/src_tree --mode xa --fixture $SP/site3_fixture --out site_bench/runs/s5/central_xa_21cells_graph.json
```
