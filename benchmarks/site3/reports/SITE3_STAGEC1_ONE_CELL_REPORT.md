# Stage C1: one cell, one TTI inference (supersedes the three-cell inference timing; the three-cell results stay as historical site measurements)

Measured 2026-11-30 on notch501: NVIDIA RTX A6000, driver 580.178.04, AMD EPYC 9124 CPU, torch 2.13.0+cu126.
Training-time accounting stays at three cells per base station.

## Fixture

- **Cell:** site 0 / cell 0, 40 UEs, 18 RBGs.
- **World:** the full 21-active-cell world. The neighbours transmit, so the cell's own CSI includes their interference.
- **Behaviour:** the neutral reported SU-PF scheduler on all 21 cells.
- **Scenarios:** the Campaign21 development seeds 28111907 and 28112916 (layout = cohort = seed, RWT fading seed).
- **Size:** 32 unique slots × 30 reps per timer.
- **What each slot holds:** the cell's Phase4WorldState (every tensor is per-cell: [40,…] or [18,…]), its own 40×18 published rates, and its SU-PF ranking inputs.
- **Location:** `/scratch/general/vast/u1472438/c1_fixtures/cell0_fixture.pt` (capture: `site_bench/c1/capture_cell0.py`).

## Timers (`site_bench/c1/one_cell_timer.py`)

All ms per cell per TTI. torch.cuda.synchronize() runs before and after every call; wall time is shown, and CUDA-event time agrees.

- **A, pure actor:** prepared one-cell device inputs → the actor's final trace, including every goal, bundle, residual, ADD or STOP round executed.
- **B, one-cell scheduler:** the cell's observation resident on the host → its validated allocation, through the native one-cell entry point act_portfolio_world. B includes:
  - SU-PF shortlist ranking from the cell's own rates;
  - H2D of the cell state and rates;
  - from_phase4, plus the X public aux for X;
  - the actor;
  - the HARQ retry merge, identity/eligibility/RBG checks and validate_cell_allocation.
- **B endpoint:** the native DownlinkSchedulingDecision built in bridge_r_action, i.e. the [8,18] int64 allocation on cuda:0 plus the candidate ids on the host.
- **The report is never read in B.** It is replaced by a sentinel: 0 report reads and 0 transmitter freezes, verified.
- **Excluded from both timers:** model loading, warm-up, training, Sionna and other cells.

## Verification (every row)

- Exactly 1 actor forward and 1 bridge call per timed call.
- Input cell 0 and output cell 0, with a single [8,18] allocation.
- No module input with a 21-, 63-, 120- or 840-sized axis.
- No hidden cell loop: act_portfolio_world has none.
- Every row's shortlist equals the recorded one.

## Results (p50 / p95 / p99 ms; 0.5 ms deadline misses)

| Run | GPU | busy/empty slots | A pure actor all p50/p95/p99 ms | A busy | A empty | B scheduler all p50/p95/p99 ms | B busy | B empty | 0.5 ms misses (A all, B all) | decision rounds | verification |
|---|---|---|---|---|---|---|---|---|---|---|---|
| X-C @0 TTI (A800 run initial actor) | RTX A6000 | 22/10 | 48.22 / 55.86 / 56.90 | 53.92 / 56.13 / 56.96 | 16.53 / 49.33 / 49.87 | 55.43 / 66.62 / 67.91 | 62.71 / 66.87 / 67.92 | 21.20 / 55.66 / 56.02 | 960/960, 960/960 | goal 3.45, bundle 2.55, residual adds 84.2 (busy mean); goal STOP-only busy slots 2 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| X-C @256 TTI (A800 run) | RTX A6000 | 26/6 | 17.76 / 19.67 / 21.98 | 17.84 / 19.75 / 22.14 | 16.59 / 17.24 / 18.62 | 29.16 / 31.90 / 33.50 | 29.31 / 32.01 / 33.87 | 21.26 / 22.23 / 24.57 | 960/960, 960/960 | goal 0.00, bundle 0.00, residual adds 116.0 (busy mean); goal STOP-only busy slots 26 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| X-C @1024 TTI (A800 run) | RTX A6000 | 19/13 | 45.97 / 50.78 / 51.43 | 46.56 / 51.12 / 51.65 | 45.18 / 47.33 / 48.37 | 52.97 / 62.60 / 63.26 | 55.83 / 62.96 / 63.31 | 50.75 / 54.25 / 54.68 | 960/960, 960/960 | goal 3.53, bundle 0.84, residual adds 73.1 (busy mean); goal STOP-only busy slots 2 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| R @96 TTI (a6000 run, exact critic) | RTX A6000 | 22/10 | 12.64 / 13.37 / 13.52 | 13.01 / 13.41 / 13.56 | 11.93 / 12.12 / 12.22 | 21.50 / 23.97 / 24.27 | 22.88 / 24.04 / 24.29 | 16.17 / 17.40 / 17.61 | 960/960, 960/960 | genuine stages 110.9, adds 110.0 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| T @80 TTI (a6000 run, exact critic) | RTX A6000 | 22/10 | 17.14 / 19.55 / 20.08 | 17.31 / 19.71 / 20.11 | 13.69 / 19.16 / 19.41 | 25.56 / 29.93 / 30.40 | 26.76 / 30.12 / 30.47 | 17.91 / 24.09 / 24.38 | 960/960, 960/960 | genuine stages 110.9, adds 110.9 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| W @208 TTI (a6000 run) | RTX A6000 | 26/6 | 70.88 / 72.25 / 72.79 | 71.06 / 72.31 / 72.81 | 69.94 / 71.09 / 71.43 | 79.90 / 82.40 / 82.99 | 80.59 / 82.52 / 83.08 | 74.26 / 75.36 / 75.65 | 960/960, 960/960 | group actions 15.6 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| X-A @656 TTI (RTX run) | RTX A6000 | 26/6 | 17.73 / 18.29 / 18.60 | 17.83 / 18.32 / 18.62 | 16.80 / 16.97 / 17.13 | 27.82 / 30.10 / 30.54 | 29.01 / 30.14 / 30.56 | 21.48 / 21.87 / 21.99 | 960/960, 960/960 | goal 0.00, bundle 0.00, residual adds 106.3 (busy mean); goal STOP-only busy slots 26 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| S pilot D3b-R1 (2-cell x 12-UE trained; categorical argmax) | RTX A6000 | 26/6 | 28.81 / 29.50 / 29.71 | 28.86 / 29.54 / 29.74 | 27.52 / 27.87 / 27.97 | 38.69 / 39.98 / 40.24 | 39.05 / 40.05 / 40.25 | 31.61 / 31.98 / 32.49 | 960/960, 960/960 | group actions 116.0 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |

## Findings

1. **No actor meets the 0.5 ms one-cell deadline.** Every one of the 960 samples per row misses it. Best is R at 12.6 ms (A) and 21.5 ms (B).
2. **Training changes X's decision rounds, and the rounds drive X's latency.**
   - At 256 TTIs (X-C) and 656 TTIs (X-A), the policy chooses goal STOP on every busy slot: 0 goal/bundle rounds, residual stage only, about 17.8 ms.
   - At 0 and 1,024 TTIs, X-C executes about 3.5 goal rounds (and bundles): 40–55 ms per slot.
   - The residual-only floor is about 17 ms.
3. **B minus A is about 7–11 ms per cell.** That's feature construction, H2D, the HARQ merge and the validity checks.
4. **PHY grant construction is NOT included and not yet measured.** The native freeze_transmitter_from_report consumes the network-wide published report: 840 UEs = 21 × 40, 187 MB per TTI on the host.
   - **FLAG:** grant construction depends on a full-network report object. Its one-cell figure stays open until a local report slice (only cell 0's 40 UE rows) exists.
5. **W is the slowest at 70.9 ms.** The validated fast W implementation applies to training only.
6. **S is the pilot D3b-R1 checkpoint,** trained at 2 cells × 12 UEs and run here at 40 UEs.

## Provenance

| Run | Source tree | Checkpoint |
|---|---|---|
| X-C | src_x 874509663cd4 | A800 run milestones tti_0000 / 0256 / 1024 |
| X-A | src_x 874509663cd4 | RTX run history/cohort_041 = 656 TTIs |
| R | src_rt 7a70129bc45f | a6000 segment-3/cohort_006 = 96 TTIs |
| T | src_rt 7a70129bc45f | a6000 segment-2/cohort_005 = 80 TTIs |
| W | src_w 058fa3eef0d0 | a6000 segment-2/cohort_013 = 208 TTIs |
| S | ORAN_S_Training_Optimization 63e525c02d94 | oran-s-d3b-r1 checkpoint.pt |

Per-run JSON: `site_bench/runs/c1/*.json`. CSV: `site_bench/runs/c1/C1_TIMING.csv`.

## Rerun 2026-12-01: notch447, RTX 6000 Ada Generation (driver 580.178.04, Intel Xeon Platinum 8462Y+), latest checkpoints

- **Setup:** same fixture, timer and verification as the RTX A6000 rows above.
- **Checkpoints:**
  - X-A at its final 1,024-TTI milestone.
  - R at 304 TTIs (a6000 segment-7/cohort_019).
  - T at 224 TTIs (segment-7/cohort_014).
  - W at 512 TTIs (segment-7/cohort_032).
  - X-C and S unchanged.
- **Snapshots:** copies in `/scratch/general/vast/u1472438/c1_fixtures/`.
- **Results:** per-run JSON and CSV in `site_bench/runs/c1_rtx/`.

| Run | GPU | busy/empty slots | A pure actor all p50/p95/p99 ms | A busy | A empty | B scheduler all p50/p95/p99 ms | B busy | B empty | 0.5 ms misses (A all, B all) | decision rounds | verification |
|---|---|---|---|---|---|---|---|---|---|---|---|
| X-C @0 TTI (A800 run initial actor) | RTX 6000 Ada Generation | 22/10 | 42.18 / 48.31 / 48.97 | 46.45 / 48.45 / 49.12 | 14.84 / 42.49 / 42.61 | 48.11 / 58.12 / 59.01 | 54.32 / 58.24 / 59.15 | 19.00 / 48.24 / 48.38 | 960/960, 960/960 | goal 3.45, bundle 2.55, residual adds 84.2 (busy mean); goal STOP-only busy slots 2 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| X-C @256 TTI (A800 run) | RTX 6000 Ada Generation | 26/6 | 15.36 / 15.54 / 15.65 | 15.39 / 15.54 / 15.66 | 14.38 / 14.48 / 14.57 | 24.95 / 25.76 / 25.88 | 25.13 / 25.77 / 25.89 | 18.51 / 18.63 / 18.72 | 960/960, 960/960 | goal 0.00, bundle 0.00, residual adds 116.0 (busy mean); goal STOP-only busy slots 26 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| X-C @1024 TTI (A800 run) | RTX 6000 Ada Generation | 19/13 | 39.60 / 43.56 / 44.04 | 40.09 / 43.79 / 44.10 | 38.49 / 40.73 / 40.92 | 45.71 / 53.46 / 54.19 | 48.08 / 53.82 / 54.22 | 44.21 / 46.30 / 46.57 | 960/960, 960/960 | goal 3.53, bundle 0.84, residual adds 73.1 (busy mean); goal STOP-only busy slots 2 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| X-A @1024 TTI (RTX run) | RTX 6000 Ada Generation | 26/6 | 15.49 / 15.91 / 16.05 | 15.55 / 15.96 / 16.06 | 14.70 / 14.98 / 15.08 | 25.11 / 26.17 / 26.28 | 25.44 / 26.20 / 26.31 | 18.84 / 19.11 / 19.19 | 960/960, 960/960 | goal 0.00, bundle 0.00, residual adds 115.7 (busy mean); goal STOP-only busy slots 26 | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| R @304 TTI (a6000 run, exact critic) | RTX 6000 Ada Generation | 26/6 | 11.13 / 11.38 / 11.56 | 11.16 / 11.40 / 11.56 | 10.29 / 10.39 / 11.21 | 18.47 / 20.33 / 20.47 | 18.67 / 20.34 / 20.49 | 13.86 / 14.01 / 14.10 | 960/960, 960/960 | genuine stages 99.3, adds 95.9 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| T @224 TTI (a6000 run, exact critic) | RTX 6000 Ada Generation | 26/6 | 14.98 / 17.75 / 18.07 | 15.89 / 17.80 / 18.09 | 11.77 / 11.89 / 12.16 | 23.16 / 26.38 / 26.53 | 23.67 / 26.42 / 26.55 | 15.47 / 15.71 / 15.83 | 960/960, 960/960 | genuine stages 99.3, adds 95.9 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| W @512 TTI (a6000 run) | RTX 6000 Ada Generation | 26/6 | 60.51 / 61.22 / 61.52 | 60.62 / 61.27 / 61.59 | 59.34 / 59.95 / 60.04 | 68.42 / 70.45 / 70.72 | 68.80 / 70.49 / 70.73 | 63.13 / 63.87 / 64.04 | 960/960, 960/960 | group actions 15.6 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |
| S pilot D3b-R1 (2-cell x 12-UE trained; categorical argmax) | RTX 6000 Ada Generation | 26/6 | 25.66 / 26.05 / 26.18 | 25.73 / 26.07 / 26.19 | 24.69 / 24.92 / 24.97 | 34.23 / 35.18 / 35.54 | 34.51 / 35.21 / 35.64 | 28.38 / 28.62 / 28.76 | 960/960, 960/960 | group actions 116.0 (busy mean) | actor calls [1], failing 0, multi-cell axes 0, report reads 0, freezes 0 |

**Findings:**
1. **RTX 6000 Ada is about 12–15% faster than RTX A6000** on identical checkpoints and inputs. For X-C: A 42.2 vs 48.2, 15.4 vs 17.8 and 39.6 vs 46.0 ms.
2. **Still no actor within the 0.5 ms one-cell deadline.** Fastest: R at 11.1 ms (A) and 18.5 ms (B).
3. **X's latency is still set by its decision path.** Final X-A (1,024 TTIs) uses the residual-only path, 15.5 ms. X-C @1,024 uses goal/bundle rounds, 39.6 ms.
4. **PHY grant construction is still open:** it needs the full-network report.
