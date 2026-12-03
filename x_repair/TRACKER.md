# Architecture X causal repair — tracker (Claude, from 2026-11-20)

## Gate 0 — provenance (done 2026-11-20)
- `ORAN_X_CUDA_Repair.zip` SHA256 f61b29e5…c615b verified; 1,400-member `ORAN_SX/SHA256SUMS.txt` passes.
- Compact kit SHA256 c5bec939…42f6; handoff read in full.
- Integrated checkout fingerprint recomputed: 2a89c67b…3cee (matches). Working copy: work/oran-phase4-integrated; preimage untouched.
- Environment: CPU only (torch 2.13.0+cu130 build, no CUDA device), Sionna 2.0.1, 2 cores, 7 GB RAM. No CHPC access; no job submitted.
- Missing attachments (not reconstructed): ORAN_X_Critic_Investigation.zip (canonical 2×2 CPU checkpoints, RESULTS/*),
  ORAN_X_CHPC_Source.zip, ORAN_X_STOP_Causal_Milestone.zip, ORAN_X_First_Step_Factorial.zip, and the job-16852770 CHPC
  step files (candidate-X-steps.json, candidate-steps/*.pt, candidate/X/checkpoint.pt, fixed-root sidecar).
- Available histories: ORIGINAL_EVIDENCE/X (original 38cb CUDA pilot: final actor + Adam moments, no initial tensors);
  AUDIT/cpu-training/{baseline,candidate}/X (CPU retrains of 38cb and e4b8 sources, per-step actors 00–08).

## Timing on this host (1 thread)
- 16-TTI X cohort collection with frames: 221 s; one native update (2 PPO epochs + critic): 124 s.

## Log
- 2026-11-20: E1 (first-update drift under behavior resampling) started.

## Predeclared confirmation seeds (recorded 2026-11-20 ~13:25 MST, while E1b was running and before any repair decision)
- Unseen confirmation seeds: 24690017, 24691026 (never used by any earlier X run in the archive; chosen by the
  +1009 pattern, not by outcome). Pilot: 22490017 22491026 22492035 22493044; historical fresh: 23590019 23591028.

## E0 — archived step histories on a fixed 32-state panel (pilot 22490017 initial-greedy states)
- Canonical CPU initial actor: goal STOP on all 14 genuine goal calls (mean margin +0.0066); residual UE on all 1,026
  genuine band calls (mean STOP margin −0.0186). Greedy service comes entirely from the residual path.
- e4b8 CPU retrain (random unscaled critic): residual margin −0.0186 → −0.0491 over 8 steps, goal +0.0066 → +0.0153.
- 38cb CPU retrain: residual −0.0186 → −0.0112 (step 2) → −0.0296; goal −0.0233 → −0.0055.
- Original CUDA final actor: goal +0.0705, residual +0.0179 (all STOP; 0 assignments on the panel).

## E1 — first native update under behavior resampling (same actor, critic, world, duals)
- 6 replicates, zero-head /1024 critic: residual STOP-margin change after 2 epochs +0.0101, −0.0125, +0.0035, −0.0087,
  +0.0093, +0.0028 (4 toward STOP, 2 toward UE); advantage mean/std 1.20–1.78.

## E1b — paired advantage treatments on the same behavior samples (8 replicates)
- residual STOP-margin drift after the first update: source −0.0002 ± 0.0095 (5/8 toward STOP); centered +0.0004 ±
  0.0077 (4/8); random unscaled critic +0.0006 ± 0.0066 (3/8). Centering does not remove the dispersion.

## E2 — first-epoch gradient agreement (6 replicates)
- cross-replicate cosine −0.14 ± 0.50 (source), −0.12 ± 0.46 (centered); STOP-subspace cosines range −0.84…+0.995;
  unbiased ‖E g‖²/noise per cohort ≤ 0; exact sign-flip agreement p = 0.97. Within-cohort split-half cosines 0.3–0.5 for
  replicates whose updates point in opposite directions (within-cohort statistics are not usable as a gate).

## Decision (14:00 MST): evidence-gated native PPO for X (x_evidence_gate.py); block 6, α 0.05, exact sign-flip test.
- Repaired source frozen for CPU acceptance at a5fb4e9c…1b86 (rep_frozen/). Non-fingerprinted tooling in chpc_x/.

## E3 — closed-loop native replicates (2a89 source, 4 cohorts)
- Native seed reproduces the canonical candidate exactly (22490017 greedy 18/1450, 22491026 13/1031, 22492035 20/…).
- Panel after 4 cohorts: native seed residual −0.0132 / goal −0.0047 (goal path activated); offset 1 residual −0.0462 /
  goal +0.0110 (goal path at STOP). Same source, same initial actor, opposite drift.

## E4 — repaired learner in closed loop (canonical geometry, 6 cohorts) and resume
- Gate block of 6 real cohorts: pairwise cosines −0.85…+0.83 (mean −0.148); observed statistic smallest of 32 patterns,
  p = 1.0; withheld; actor unchanged (weights digest = initial).
- Tiny-world gated resume (10 cohorts, interrupted after 7 inside a block): exact (learner, Adam, RNG, duals, reports).

## E5 — CPU matched matrix and acceptance (8 seeds × greedy/sampled; SU-PF)
- Initial and native-seed reference reproduce the earlier canonical numbers exactly (pilot 31.83% / 24.85%,
  fresh 39.53% / 30.20%). Confirmation: initial 36.10%, reference b0 26.85%, b1 27.63%. Reference b1 pilot 33.35%,
  fresh 35.68%.
- scientific_phase4_x.py: FAIL (scientific), exit 3. C1–C4, C6–C8 pass; C5 (learning gain) +0.00 pp on every split.

## Tests (CPU)
- New: test_x_evidence_gate.py 10, test_x_scientific_acceptance.py 14.
- tests/portfolio on the repaired source: 164 passed, 1 skipped, 3 failed; on the unchanged 2a89 reference: 140 passed,
  1 skipped, the same 3 failed. All 3 are GPU-only tests (test_temporal_engineering_gpu.py) that need an NVIDIA driver.
- chpc_x wiring on CPU: x_history_probe (reproduces E3), x_gpu_smoke (deterministic, CPU/CPU identical),
  x_first_update_replicates rep 0 (reproduces E1b rep 0 exactly), submit dry run.
