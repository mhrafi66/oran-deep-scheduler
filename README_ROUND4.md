# Phase V / Round 4 — Synchronized Local Schedulers with Scheduled Inter-Cell Interference

## Scope

This patch targets the **clean Round 3 branch** `phase5/round3-training-world` at commit prefix `3c5eaeb`. It is opt-in and only **adds** modules/scripts/tests; it does not change the Nokia reproduction, Round 1 causal HARQ, Round 2 causal transmitter, or Round 3 reward/observation/GAE code.

In the deployment model there are **21 local scheduling instances** (one per logical cell), possibly sharing weights. There is **no centralized deployed actor**. At one physical TTI the trusted simulator collects all 21 completed per-cell actions/beam plans, computes each UE's desired signal and action-dependent interference from the *other cells' frozen precoders and active RBGs*, and only then commits all 21 per-cell packet events. No new actor observation is returned until the whole joint transition is ready.

- `src/oran_scheduler/simulator/phase4_coupled_phy.py`: `SilentCell`, `scheduled_interference_covariance`, `decode_coupled_frozen_plans`. Implements per-cell/RBG \(\sum_{b\ne c} (P_b/L_b) H_{u,b}W_{b}W_{b}^{H}H_{u,b}^{H}\) on the hidden **actual** channel for the receiver. Transmit beam and MCS are still decided by Phase IV's *reported* CSI path.
- `src/oran_scheduler/simulator/phase4_joint_world.py`: `LocalCell`, `Phase4JointWorld`. Refuses missing-cell manifests, wrong frozen UE map, action/beam mismatch, mixed TTIs and simultaneous duplicate physical UE ownership. Uses one synchronous barrier, local queue/HARQ worlds and their own 43-cost objective ledgers. Cell order is irrelevant to the already-frozen PHY. On a partial commit exception it becomes poisoned until reset; there is **no transactional rollback**.
- `tests/simulator/test_phase4_coupled_phy.py`: analytical two-cell and 21-active-cell covariance tests with a test-only 1-RX SINR function, two-RX/two-stream covariance math, silent neighbor, beam dependence, missing cells and reorder.
- `tests/simulator/test_phase4_joint_world.py`: two independent local cell packet worlds; joint clock, original reward, order invariance, frozen-action validation, UE identity, late errors.
- `scripts/run_phase4_round4_real_sionna_smoke.py`: real generated-Sionna with the paper-mode antenna array, 21 BSs and 2 traffic-bearing UEs, one *local* Phase4TrainingWorld per BS (19 explicitly silent); real frozen RZF and Sionna link adaptation, jointly coupled packet/HARQ evolution, 43 costs and a closed cohort. Two active BSs deliberately selected for a nontrivial interference check. This is a **small integration smoke**, not an end-to-end 21-active-actor statistical experiment.
- `scripts/run_phase4_round4_gpu.slurm`: GPU acceptance test on Notchpeak, then Round 3 generated-channel regression.

## Scientific limitations to retain in reporting

1. **Reduced band only** (18 PRBs, 18 equal-width RBGs). Full 273-PRB uneven spans are Round 5.
2. Reports use the current **ideal-SVD surrogate** and an optional scalar report-side interference floor. The receiver sees actual scheduled beams, but reported future interference/CQI calibration is not yet complete.
3. The test exercises 21 separate *local simulators*, but only 2 transmit in the generated-channel smoke. Unit tests exercise 21 *simultaneously transmitting* cells analytically. A 21-cell loaded **generated-Sionna** campaign is pending full-scale readiness validation.
4. Packet ownership is fixed per cell. Handover, global UE-ID routing, common-random-number experiments, and reproducibility across live mobility need Round 5/6 acceptance.
5. The system-level Sionna link abstraction is not a bit-accurate coded PDSCH/HARQ validation. The old always-on isotropic baseline is intentionally preserved as a separately labeled diagnostic.
6. No six-policy training, deployment measurements, or full-world S/P replay are claimed.
7. Do not let deployed actors access `current_h_freq`, `ActualGrantSINR`, private decoder results, or local `Phase4TrainingWorld` objects. Pass only `Phase4JointWorld.states` (public) to local policies; trusted orchestration freezes all plans before physical evaluation.

## Acceptance gates

1. Local selected regressions green; no failures, expected Sionna/GPU skips allowed locally.
2. Real CHPC Sionna GPU smoke produces all markers:
   - `PHASE4_ROUND4_REAL_SIONNA_NEIGHBOR_MUTE_PASS`
   - `PHASE4_ROUND4_REAL_SIONNA_ORDER_INVARIANCE_PASS`
   - `PHASE4_ROUND4_21_LOCAL_SCHEDULER_BARRIER_PASS`
   - `PHASE4_ROUND4_ORIGINAL_PACKET_LEDGER_PASS`
   - `ROUND4_21_CELL_WORLD_GPU_PASS`
   - `ROUND4_COUPLED_GPU_PASS`
3. Do **not** commit until all markers and Slurm COMPLETED 0:0 are verified. If failure, send full log; do not manually patch live code.

## Environment

CHPC `oran_scheduler` Conda environment, Torch with GPU and Sionna 2.0.1, `cuda:0` on an allocated Notchpeak GPU. Existing baseline reproduction files remain byte-for-byte unchanged.
