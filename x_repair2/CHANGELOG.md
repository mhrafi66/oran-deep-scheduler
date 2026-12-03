# Architecture X — changes relative to a5fb4e9c…1b86 (previous evidence-gated repair)

Native X PPO, the evidence gate, the X actor, the PHY, Sionna, packet deadlines, HARQ and ACK/NACK accounting, rewards
and costs are unchanged. With `x_credit` absent from a config, the learner runs exactly the a5fb code path (native or
gated). `source.diff` holds the full diff.

## Source (fingerprinted)

**`src/oran_scheduler/rl/portfolio/x_credit.py` (new): cell-immediate credit assignment.**
- `cell_action_rewards`: the action-dependent part of each active cell's native Lagrangian step,
  D = s·(Σ_u (1+λ_u)·timely_u − Σ_k λ_k·failed_k). It fails closed unless D plus the exogenous offered-demand terms,
  reconstructed from the per-UE costs, reproduces the native step and the per-UE timely bytes reconcile with the reward.
- `immediate_credit`: I[t,c] = D[t + ack_delay − 1, c], the record in which TTI t's transport blocks are first
  acknowledged.
- `block_batches`: leave-one-out baselines at the same (TTI, cell) over the other cohorts of a block, with one common
  advantage scale.
- `CreditWindow`: the baseline is the mean over the previous W cohorts, with state for checkpoints.
- `CreditBatch` is a drop-in for `FrozenPrefixBatch`, so the unchanged `prefix_ppo_epochs`,
  `pooled_prefix_ppo_epochs` and `surrogate_gradient` consume it. Every genuine component of a cell-TTI gets the same
  advantage, exactly as in the native estimator: one scale for all alternatives.

**`src/oran_scheduler/rl/portfolio/integrated_training.py`.** With `x_credit` in the config, `update()` routes to
`_x_credit_update` and does not evaluate or fit the X critic (the critic is unused by this estimator and stays at its
initial state). Two baselines are available:
- **window:** per-cohort native PPO (native update schedule). The first cohort only fills the window.
- **block_loo:** cohorts are collected under the unchanged actor and the sign-flip agreement of the per-cohort gradients
  is always recorded. With `x_update_gate`, an update is applied only if p ≤ α; without it, every block gets one pooled
  PPO update.

Checkpoints are taken only at block boundaries, and the window history is part of the learner state.

**`src/oran_scheduler/rl/portfolio/campaign_contract.py`.** `validate_x_credit` (standard library only):
- the key is X-only and needs a temporal protocol;
- estimator `cell_immediate`, baseline `block_loo` or `window`, block size 2–16;
- a window baseline cannot be gated;
- the gate and credit block sizes must match.

**`src/oran_scheduler/simulator/phase4_objective.py`, `phase4_training_world.py`.** `ObjectiveIncrement` and
`Phase4WorldTransition` carry `timely_by_ue` and `failed_by_ue`: the per-UE decomposition of the same post-barrier event
batch the reward and costs already come from. Sums equal `timely_bytes` and `failed_bytes`. This is training-only
feedback, never an actor input. Defaults are empty, so other architectures are unaffected.

**`src/oran_scheduler/rl/portfolio/physical_trajectory.py`.** Each TTI record stores `ue_feedback` [21,2,40], and
`PortfolioPhysicalTrajectory.physical_ue_feedback` returns [T,21,2,40], or None if any record lacks it.

**`scripts/scientific_phase4_x.py` (v2).**
- Replicates are declared in `bindings.json`; a missing replicate means incomplete evidence, never a smaller sample.
- Evidence checks: C1 complete matrix (all replicates), C2 bindings (PF included), C3 offered-packet identity across all
  arms and replicates.
- Per-replicate checks: R1 greedy service on every seed, R2 learning gain > 0 on pilot, fresh and confirmation, R3 no
  loss against the replicate-matched reference, R4 sampled loss ≤ 2 pp, R5 ≥ 1 accepted actor update with a nonzero
  parameter change and changed weights.
- Whole-run checks: C4 every replicate passes, C5 exact resume with an accepted update after the restore, C6 SU-PF
  present and MU-PF status declared.
- It reports replicate mean, sd, 95% t-interval, losing seeds and a classification. Exit 0 PASS, 3 scientific FAIL,
  2 incomplete.
- `scripts/scientific_phase4_x_v1.py` keeps v1 for the 2026-11-20 evidence.

**`configs/temporal/`.**
- `X_native.json` is the 2a89 native X config, byte-identical (ablation A).
- `X_credit.json` is credit with a window baseline (C).
- `X_credit_pooled.json` is credit with a 6-cohort leave-one-out block and pooled PPO (D, the candidate).
- `X_credit_gated.json` is D with the 6-cohort evidence gate.
- `X_credit_tiny_test.json` is the tiny test world.
- `X.json` and `X_gated_pilot.json` (B) are unchanged.

**`tests/portfolio/`.**
- `test_x_credit.py`: 6 tests on real tiny-world cohorts (per-UE feedback reconciliation, action/exogenous
  decomposition, lag, leave-one-out baselines, native PPO and gate on credit batches, learner modes and checkpoint
  boundaries).
- `test_x_scientific_acceptance_v2.py`: 11 tests.
- `test_x_acceptance_workflow.py`: 5 tests that run the real orchestrator and Slurm batch script (stub conda) and
  assert exit 3 for a C5 failure and for zero service, 2 for a missing replicate, 0 for a pass and 4 for an engineering
  failure.
- `test_x_scientific_acceptance.py` now imports v1.

## CHPC tooling (`chpc_x/`, not fingerprinted)

- `run_x_gpu_acceptance.sh` v2:
  - every step is recorded in `status/steps.jsonl` and does not abort the others;
  - `ENGINEERING_STATUS.json` is separate from `ACCEPTANCE.json`;
  - every declared replicate of the candidate (D) and reference (A) is evaluated and accepted, and ablations B and C
    are trained and evaluated;
  - the exit status (0/3/2/4) is propagated to the Slurm job.
- `make_bindings.py` v2: all declared replicates, accepted-update counts, actor parameter change, resume evidence,
  baselines.
- `x_gate_resume_check.py` v2: counts accepted updates overall and after the restored checkpoint; optional
  `X_TRAIN_LAUNCHER`.
- `x_gpu_acceptance.slurm`: 12 h.
- `README_CHPC_X.md` v2: history-collection and launch commands, exit-status table.
