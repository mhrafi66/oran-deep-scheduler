# Stage 3f: three-cell base-station deployment benchmark

**Question.** Can one base station issue valid grants for its three cells by the slot deadline, while its own learner
keeps up with the incoming data?

**Answer: no, for every architecture, with the current reference implementations on this hardware.**

* Scheduling alone misses the 0.5 ms slot by about 400–700×. The time until the last of the three grants is ready is
  196–353 ms (p50) for the learned policies and 101 ms for local PF.
* Only X-C has a learner that is site-local. Its genuine update takes 11.5 s for 16 site TTIs (8 ms of air time), so it
  uses about 0.07 % of the incoming data.
* Running both at once is open-loop unstable. Every one of 200 arrivals misses the deadline, and the backlog grows
  without bound. Even so, real learner updates did complete and were published during scheduling.
* R, T, W, S and X-A can schedule from local inputs only. Their learning, however, needs 21-cell critics or global
  advantages. S also needs simulated counterfactual branches.

## 1. Simulation versus deployment

| | Simulation (how the models were trained) | Deployment (this benchmark) |
|---|---|---|
| Models | one shared model per architecture, trained from all 21 cells | 7 sites, each with one independent model for its 3 cells |
| Measured here | centralized learner time per cohort (from earlier reports, own column in §4) | single-site wall time (modes A, B and C) |
| Aggregate compute | 21 cells on one GPU | 7 times the single-site figures, on 7 independent site computers (not summed with centralized time) |

## 2. Site workload (fixture)

| Item | Value |
|---|---|
| Site | site 0 = cells {0, 1, 2}: one `bs_loc`, azimuths 60/180/300°, the centre site of the 7-site / 21-cell topology |
| Interference | all 21 cells active during capture (`active_cells=21`). The six other sites schedule and transmit as interferers |
| UEs | 40 per cell (120 per site, 840 in the world) |
| Band | **REDUCED BAND: 18 RBGs.** The trained actors have fixed 18-RBG heads, so the preferred 273-PRB fixture is unsupported. Every latency is for the 18-RBG problem |
| Slot | 0.5 ms (deadline); 0.1 ms (provisional planning target) |
| Load | X_credit temporal configuration: packet arrivals, HARQ and deadlines as in the X campaign. Measured: 71 of 96 site cell-slots busy |
| Policy / data | X-C actor from the 12-cohort pilot snapshot `cand_b0`; behaviour-consistent capture of 2 cohorts × 16 TTIs (cohort indices 12 and 13; seeds 20502125 and 20503134) = 32 site TTIs = 96 site cell decisions |
| Hardware | 1 NVIDIA RTX 6000 Ada (48 GB), 4 allocated cores of an Intel Xeon Platinum 8462Y+, 80 GB RAM, one CUDA stream per process |

The fixture is a trace replay. For R, T, W, S and X-A it is an **observation replay**: the inputs are valid local
observations of the same physical world, but the actions are X-C's behaviour, not theirs.

## 3. Results by mode

### Mode A: scheduling alone (site TTI = the 3 grant paths; time until the last grant is on the host)

Timing boundary: local inputs in host memory → per cell, H2D transfer, `act_portfolio_world` (actor, legality and HARQ
retry reservation, MU-MIMO transmitter freeze = grant) → grant back on the host. Each run times 64 warm slots (3 passes ×
32 slots, first pass dropped).

| Policy | site p50 (ms) | p95 | p99 | max | per-cell p50 | peak GPU (MiB) | decisions |
|---|---:|---:|---:|---:|---:|---:|---|
| X-C sampled | 251.4 | 325.9 | 329.8 | 330.8 | 83.1 | 304 | 96/96 bitwise equal to the recorded behaviour |
| X-C sampled, shared report (exact) | **217.7** | 289.5 | 295.6 | 296.2 | 66.2 | 389 | 96/96 bitwise |
| X-C greedy | 269.1 | 319.4 | 320.5 | 323.4 | 90.0 | 304 | — |
| X-A | 251.5 | 318.0 | 325.4 | 325.4 | 83.2 | 304 | observation replay |
| R | 196.2 | 222.5 | 223.3 | 223.3 | 65.2 | 303 | observation replay |
| T | 213.3 | 251.1 | 257.8 | 257.8 | 71.0 | 304 | observation replay |
| W | 353.5 | 372.2 | 374.9 | 374.9 | 117.4 | 303 | observation replay |
| S | 247.7 | 274.1 | 278.7 | 278.7 | 82.3 | 308 | observation replay |
| Local PF (reported SU-PF) | 101.3 | 168.2 | 168.7 | 168.8 | 18.9 | 304 | **indicative only**: 102 of 288 cell runs rejected the X-C MU HARQ retries ("overlapping single-user HARQ RBGs"), so those cells did less work |

Every policy misses both the 0.5 ms deadline and the 0.1 ms target on all 64 slots.

**Where one cell's 89 ms goes** (X-C, `profile_grant.txt`):

* 25 % host→device transfer: 683 small `.to()` calls per 30 cells;
* 43 % X actor rollout: goal, bundle and 8 sequential residual steps;
* the rest is the transmitter freeze, allocation validation and `isfinite` checks.

**Exact first fix.** Transfer the published report once per slot instead of once per cell. This cuts the site p50 from
251 ms to 218 ms (−13 %) with bitwise-identical decisions.

### Mode B: X-C site learner alone (`learn_site.py`)

| | cohort 0 (fills the baseline window) | cohort 1 (genuine update) |
|---|---:|---:|
| update seconds | 0.005 (no update by design) | **11.53** (PPO epochs 9.15 + surrogate diagnostic 2.37) |
| optimizer steps / accepted | 0 | 2 / [True, True] |
| site TTIs / decisions / genuine components | 16 / 48 / — | 16 / 48 / 355 |
| site TTIs per second | — | 1.39 (incoming: 2,000 per second) |
| fraction of incoming data used | — | **0.069 %** |
| weight publication (state_dict → host → atomic file) | 1.3 ms | 1.3 ms |
| peak GPU | 3 MiB | 72 MiB |

### Mode C: concurrent (`concurrent_site.py`: open-loop arrivals every 0.5 ms; learner in a separate process on the same GPU)

| Metric | Value |
|---|---|
| arrivals | 200 site TTIs (600 cell grants) |
| latency p50 / p95 / p99 / max | 47.3 s / 68.4 s / 70.3 s / 70.9 s. p99.9 not reported: it needs ≥1,000 arrivals, which would take about 5 min of compute while the backlog keeps growing |
| misses at 0.5 ms / at 0.1 ms | 200/200 and 200/200; longest miss run 200 (all of them) |
| service time per slot, p50 | 294 ms (1.17× the mode-A time: GPU and CPU contention) |
| backlog at the end | 141,706 slots (71 s of arrivals), growing linearly. The system is unstable |
| learner updates completed **while scheduling** | **2 genuine accepted PPO updates** (21.4 s and 21.2 s: 1.86× the mode-B time under contention) |
| weight loads by the scheduler | 4: at arrivals 0, 43, 49 and 90; 18–32 ms each |
| publication → pickup | about 50 ms (picked up at the scheduler's next slot boundary) |
| policy lag | 1 learner version at pickup. Measured in arrivals the lag is meaningless here: the scheduler is 47 s behind the clock |

### Slot classes and X ADD/STOP (`slot_classes.json`, X-C behaviour on the 96 site cell-slots)

| Class | Count |
|---|---:|
| busy (at least 1 RBG granted) | 71 |
| structural no-service (no legal ADD and no legal goal: nothing to decide) | 25 |
| STOP (a legal ADD existed but nothing was granted) | 0 |

On eligible residual (band, step) pairs (some ADD legal):

* 3,026 pairs in total: **2,407 ADD** and **619 STOP**;
* goal stage, on eligible steps: 176 goals and 33 STOPs.

## 4. Comparison table

All latencies are single-site wall time, reduced band (18 RBGs). The centralized learner column comes from earlier
reports on the 21-cell (R/T: 15-cell) simulation and is **not** a site figure.

| Arch | Local inputs (scheduling / learning) | Grants alone, site p50 / p99 (ms) | Grants with learning: latency / miss rate | Pure site learner time | Centralized learner time per cohort (simulation) | Peak GPU, scheduling / learning | Largest obstacle | Smallest change worth testing |
|---|---|---|---|---|---|---|---|---|
| **X-C** | local / **local** (boundary tests pass) | 251 / 330 (218 / 296 with the shared report) | p50 47.3 s / **100 %** (unstable queue) | **11.5 s per 16 site TTIs** (0.07 % of data) | about 5.8 s (21 cells, reference) | 304 / 72 MiB | per-cell Python grant path (H2D + sequential 8-step residual rollout) is about 500× over the slot | one batched 3-cell forward + device-resident inputs; then a CUDA graph of the actor |
| **X-A** | local / **not local**: 21-cell critic, advantage = mean over 21 cells | 251 / 325 | not runnable site-locally | — (needs the remote cells' frames and returns) | 22.6 s (graph mode) | 304 / — | learning needs a 21-cell value/advantage | 3-cell X prefix critic (versioned model change) |
| **R** | local / **not local**: 21-cell PublicWorldFrame critic + global advantage | 196 / 223 | not runnable site-locally | — | about 96 s autonomous (PPO 41 + shared fit 50 + freeze 5) | 303 / — | same as X-A, plus the critic fit | 3-cell critic + site-mean advantage |
| **T** | as R (subset + allocation) | 213 / 258 | not runnable site-locally | — | as R | 304 / — | as R | as R |
| **W** | local / **not local**: one scalar advantage per world TTI from all 21 costs | 353 / 375 (slowest: 1,013 groups × 18 RBGs) | not runnable site-locally | — | 97 s (exact_fast + cached) | 303 / — | world-scalar V-MPO advantage; largest actor | site-scalar advantage over a 3-cell critic |
| **S** | local / **not local and not live-observable**: world-Q over the 21-cell joint allocation + matched ADD/STOP contrasts from simulated branches | 248 / 279 | not runnable site-locally | — | graph + reuse, 3.31× (S handoff) | 308 / — | counterfactual contrast labels need two simulated branches from one state | a taken-action-only (no-contrast) site Q target as a separate versioned experiment |
| **PF (local)** | local / none | 101 / 169 (indicative) | — | — | — | 304 / — | Python transmitter freeze; cannot represent MU HARQ retries | MU-aware PF reservation; it is also a floor: even PF is 200× over the slot |

**Duals.** Every learner (X-C included) reads dual prices from a central controller. They are fixed per cohort, so a
site needs its 3 rows pushed from the controller, or a local dual update.

## 5. Dependency / locality and boundary tests

The full table is in `SITE3_DEPENDENCY_TABLE.md`. Boundary results:

| Test | Perturbation (the site's records and RNG are fixed) | Result |
|---|---|---|
| Scheduling, X-C | every published-report row of UEs outside site 0 randomised (CSI snapshot, effective channels, rank) | **96/96 decisions bitwise identical** (the perturbation runs inside the timed region, so this run's timing is invalid) |
| Learning, X-C | remote cells 3..20: reward/cost feedback, per-UE ACK/deadline feedback and initialization feedback randomised | **identical update rows and actor sha256** (`e59a1cc5…` after cohort 1) |
| Learning, live re-run | `tests/test_site3_boundary.py::test_live_learning_boundary` | pass |

S: the matched ADD/STOP counterfactual labels enter at `world_critic.contrast_set`. That set is built from
`prefix_replay` rows ('contrast'), which come from `physical_branch_ttis` slice branches simulated from one saved
state. A live site observes only the taken branch.

## 6. Provenance

| Item | Value |
|---|---|
| X tree (X-C, X-A, PF) | `~/ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated`, fingerprint `0a4f8f8c5ed684b62d72270b598de93425ec5e1210be8e94d36ee3feb4cba04e` |
| R/T/W tree | `~/ORAN_RWT_Teacher_Optimization`, `2c0f46eae27c8ba47f8cffda7ff3294f34f8ecf4c07c9c01c0bc068795951c41`; checkpoints `oran-rwt-long-15cells-20261119T211737Z/{r/segment-0/cohort_001, t/segment-2/cohort_013, w/segment-1/cohort_012}.pt` |
| S tree | `~/ORAN_S_Training_Optimization`, `63e525c02d94763915bdd9976b4c5a7b5096be4b7a2c26d4b1f355e2a00110de`; checkpoint `oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt` |
| X snapshots | `oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/{cand_b0 (X-C), ref_b0 (X-A)}/checkpoint.pt` |
| Harness sha256 | listed in `SITE3_HANDOFF.md` |

The four reserved X confirmation seeds were not used, and no training campaign was submitted.
