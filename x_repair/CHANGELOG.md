# Changes from the authoritative source 2a89c67b…3cee

New source fingerprint: a5fb4e9c6df3ddcc78c17e6a53702912fd84fe651fdeea6cdea4fa9e8e0b1b86 (590+ files under src, scripts,
configs, tests; `SOURCE_SHA256`). The unchanged original checkout ships as `reference/oran-phase4-integrated-2a89.zip`
(SHA256 99db130a…a7c0; its extracted fingerprint is 2a89…). `x_repair/source.diff` is the complete source-relative diff.

## Learner (X only)

- `src/oran_scheduler/rl/portfolio/x_evidence_gate.py` (new): `XUpdateGate`, `surrogate_gradient` (native first-epoch
  PPO gradient of one cohort), `sign_flip_agreement` (exact sign-flip test of per-cohort direction agreement),
  `pooled_prefix_ppo_epochs` (native clipped PPO over the pooled block; identical to `prefix_ppo_epochs` for one batch).
- `src/oran_scheduler/rl/portfolio/integrated_training.py`: when the config carries `x_update_gate`, X collects a block of
  cohorts under the unchanged policy and applies the pooled native PPO only if the block's gradients agree; otherwise the
  actor and its Adam state are untouched. The critic is fitted every cohort as before. `commit_boundary()`; `state_dict()`
  refuses a partial block. Without the key nothing changes (R, S, W, T, P and native X untouched).
- `src/oran_scheduler/rl/portfolio/campaign_contract.py`: optional X-only `x_update_gate` key with standard-library
  validation (block 2–16, α ≤ 0.1, α must be attainable: 2/2^K ≤ α).
- `scripts/run_phase4_integrated.py`: saves a checkpoint only at a learner commit boundary (always true for non-gated
  learners).

## Configuration

- `configs/temporal/X.json`: adds `x_update_gate {block_cohorts 6, alpha 0.05, statistic sign-flip-unit-direction-v1}`.
  The canonical protocol is otherwise unchanged (4 cohorts, so the gate makes no decision there).
- `configs/temporal/X_gated_pilot.json` (new): same, with `max_cohorts` 24 for the bounded GPU acceptance.

## Evaluation and acceptance

- `scripts/scientific_phase4_x.py` (new): fail-closed acceptance over matched evaluation units (initial, candidate,
  reference, SU-PF) on pilot, fresh and predeclared confirmation seeds. Writes `ACCEPTANCE.json` always; exit 0 PASS,
  3 scientific FAIL, 2 incomplete or mismatched evidence. `scripts/scientific_phase4_sx.py` is unchanged.
- `scripts/x_eval_unit.py` (new): one matched evaluation rollout (native protocol) with grant trace, ACK/NACK counts
  and native STOP diagnostics (goal / bundle / residual).
- `scripts/x_replicate_train.py` (new): resumable training replicate; `--behavior-seed-offset` changes only the
  behavior-sampling seed (offset 0 = native run).

## Tests (new)

- `tests/portfolio/test_x_evidence_gate.py` (10): calibration of the agreement test, equivalence with native PPO,
  identity of the surrogate gradient with the native first-epoch gradient, withholding on noise with the actor and Adam
  untouched, opening on agreement in both directions (a measured-better STOP is learned, a measured-better goal is
  learned), checkpoint boundary, X-only config.
- `tests/portfolio/test_x_scientific_acceptance.py` (14): the job-16852770 transcript is a scientific FAIL, a complete
  improving matrix passes, and 11 kinds of missing or mismatched evidence or failed criteria fail.
- `tests/portfolio/data/x_cuda_16852770_rows.json`: the transcript rows (copied unchanged from EVIDENCE/cuda-16852770.json).

## Not fingerprinted (hashed in SHA256SUMS.txt)

- `chpc_x/`: GPU smoke, first-update replicate study (with the device-matched control), history probe, read-only history
  collector, gated resume check, replicate summary, bindings writer, orchestrator, Slurm script and submit wrapper.
- `reference/`: the original 2a89 checkout. `x_repair/`: reports and evidence.
