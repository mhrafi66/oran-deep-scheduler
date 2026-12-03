# Architecture X — learning repair tracker (Claude, from 2026-11-22)

## Gate 0 — provenance (2026-11-22 15:05 MST)
- `ORAN_X_Evidence_Gated_Repair.zip` SHA256 a0ac5ade…f358 re-extracted; 908-file manifest passes; fingerprint
  a5fb4e9c6df3ddcc78c17e6a53702912fd84fe651fdeea6cdea4fa9e8e0b1b86 recomputed and equal to SOURCE_SHA256.
- Host: CPU only (torch 2.13.0+cu130, no CUDA device), 2 cores, 7.8 GB RAM. No CHPC access; no job submitted.
- Predeclared seeds unchanged: pilot 22490017 22491026 22492035 22493044; historical fresh 23590019 23591028;
  confirmation 24690017 24691026 (declared 2026-11-20 before any repair decision).

## Engineering findings
- The PHY step's cost is ~100% Sionna CIR generation. The CIR of (receiver, TTI) is deterministic for a fixed
  layout/channel seed, and all training cohorts share one layout. An experiment-harness memo (`tools/cirmemo.py`,
  installed by `tools/memo_run.py`; PHY source untouched) gives bit-identical training (verified on a 5-cohort tiny run,
  every report equal) and cuts a canonical cohort from ~220 s to ~55 s. The X critic fit costs ~140 s per native update.
- Counterfactual world copies must save and restore the TemporalRadio report state (report, rates, valid, report_key):
  policy_step reads it directly. With that, factual replays from copies are exact (18/18 states).
- The new source with `X_native.json` reproduces the 2a89 native replicate (behavior offset 1) exactly: timely bytes,
  assignments, actor losses and critic values for cohorts 0–3.

## Experiments (details in EXPERIMENTS.json, evidence/)
- E6: 12 on-policy cohorts of the initial actor, saved with per-UE ledgers.
- E7: Lagrangian decomposition (exact), lag structure (first ACK at record t+1), native advantage anatomy (72% TTI
  index), per-estimator and per-factor gradient agreement.
- E7b–E7f: STOP-credit variants; projection of updates on the STOP-margin gradients (native 10/12 toward STOP,
  cell-immediate 3/12, per-UE sum-credit 11–12/12); gate power vs block size; entropy has no effect.
- E8: one pooled PPO update per estimator, CRN-matched evaluation (6 held-out training-layout cohorts × greedy and
  sampled, 4 pilot seeds greedy).
- E9: 70 matched counterfactuals with common random numbers at 18 states.

## Decision (2026-11-22 ~16:50 MST)
- Estimator `cell_immediate` (first-ACK per-cell action reward, LOO or window baseline), fed to the unchanged native
  PPO, trust guards and gate. Rejected: per-UE sum-STOP credit (consistent but STOP-biased), per-UE STOP-zero (no
  signal), cell return-to-go (no signal), HARQ window (not better).
- Ablations: A native (`X_native.json`), B gated native (`X_gated_pilot.json`, unchanged), C credit with a window
  baseline and native per-cohort updates (`X_credit.json`), D credit with a 6-cohort LOO block and pooled PPO
  (`X_credit_pooled.json`, candidate). 3 behavior replicates × 18 cohorts each, matched evaluation on all 8 predeclared
  seeds, CPU acceptance v2 (D vs A).
- Source frozen for the ablations at fingerprint 0a4f8f8c5ed684b62d72270b598de93425ec5e1210be8e94d36ee3feb4cba04e
  (2026-11-22 17:15 MST).

## Tests (CPU)
- tests/portfolio: 186 passed, 1 skipped, 3 failed. The 3 failures are the GPU-only tests in
  test_temporal_engineering_gpu.py, which need an NVIDIA driver and fail the same way on the unchanged a5fb and 2a89
  sources. New: test_x_credit.py 6, test_x_scientific_acceptance_v2.py 11, test_x_acceptance_workflow.py 5.

## CPU ablation results (2026-11-23, 06:58 UTC; details in REPORT.md)
- All 12 runs completed (18 cohorts each); 216 matched evaluation units (8 seeds; initial, PF, 12 trained models).
- Predeclared candidate D (credit, pooled 6-cohort blocks): acceptance FAIL (scientific), "no learning": 3 accepted
  updates per replicate, sampled delivery unchanged, greedy gain negative on the fresh split in all 3 replicates.
- C (credit, native per-cohort updates; 17 accepted updates): sampled gain positive on every split in all 3 replicates
  (+1.5 to +4.6 pp); greedy gain positive on pilot and confirmation in all 3 replicates, but −1.47 pp on the fresh split
  in 2 of 3. Replicate C_b2 passes every per-replicate criterion; the aggregate fails. C was NOT predeclared; its
  result is exploratory.
- A (native): greedy −7.3/+3.5/−15.1 pp on pilot (b0/b1/b2), no sampled gain. B (gated native): b0 opened once and lost
  17–25 pp greedy; b1 never opened (= initial); b2 opened once, mixed.
- The new source with `X_native.json` reproduces the 2a89 native replicates b0 and b1 exactly (cohorts 0–3).
- The D resume check is exact; the pooled update at cohort 11 after the restore at 6 is reproduced
  (accepted_after_resume_point 1). The first summary under-counted the block (fixed in x_gate_resume_check.py; both files
  are kept).
- Evaluation harness finding: the checkpoint runtime contract hashes importlib distributions over sys.path, duplicates
  included, so repeated in-process runs that keep inserting paths change the hash. abl_eval resets sys.path before every
  unit. Separate processes on CHPC are unaffected.

## Predeclaration for the confirmatory GPU run (2026-11-23 ~07:05 UTC, before any GPU run)
- Candidate: C = `configs/temporal/X_credit.json` (cell-immediate credit, window baseline, native per-cohort PPO).
  Reference: A = `X_native.json`. Ablations: B = `X_gated_pilot.json`, D = `X_credit_pooled.json`.
- Splits unchanged (pilot, historical fresh, confirmation), plus extra never-used replication seeds
  25790023 25791032 25792041 25793050 (chpc_x/x_extra_split.py), because C was selected after its CPU results on the
  predeclared seeds were known.
