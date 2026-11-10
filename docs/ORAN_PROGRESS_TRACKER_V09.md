# ORAN Phase IV progress tracker — v0.9

| Gate | Status | Evidence / next requirement |
|---|---|---|
| Six frozen designs (R/S/W/X/P/T) | DONE | Four learning families, Phase IV authoritative |
| Corrected Sionna simulator and original-packet ledger | REDUCED-PHY PASS | Three active cells; full scale not validated |
| Five architecture sampled real-PHY service | GPU PASS | X 256, S 512, W 320, P 448, T 448; PF 832 (untrained, tiny cohort) |
| Native physical trajectories and full 21 x 44 feedback | GPU PASS | v0.5-v0.6, completed-cohort controls |
| W actual physical-return V-MPO actor update | GPU PASS | v0.7 58 tensors, real delayed ACK feedback |
| W 21-cell full-pool 44-component value update | **GPU PASS** | v0.8 loss .0133697 -> .0132583; only output-head 2 tensors on zero-head first step |
| W adaptive eta/alpha and fresh critic-carryover | **v0.9 CPU PASS; GPU PENDING** | 2+ completed cohorts and checkpoint/resume diagnostic |
| W full constrained V-MPO | NOT DONE | Real 43 service prices, 4 fresh completed cohort price update, full rollout, resume equivalence |
| S full twin-Q joint sampled MPO | NOT DONE | Replay, targets, twin complete-allocation Q |
| X packet-prefix PPO | NOT DONE | Prefix critic and genuine goal/bundle/residual ratios |
| P causal Expert Iteration | NOT DONE | Calibrated belief and nonclairvoyant planning teacher |
| T hierarchical subset/allocation PPO | NOT DONE | Shared 40-to-10 encoder and jointly learned allocator |
| R fair corrected 21-cell training | NOT DONE | Preserve old R experiments, retrain independently |
| Six independent Slurm GPU trainers | NOT DONE | One simulator / one GPU allocation / per-run checkpoints |
| **GPT-6 Astra adversarial audit** | **MANDATORY BEFORE FULL SCALE** | Verify source masks, action laws, causal PHY, reward/dual timing, exact replay, resume and fairness |
| Full-scale six-job campaigns | **BLOCKED** | Only after Astra audit and all readiness gates |

v0.9 tests are CPU-only until the user reports actual GPU execution. The `v0.8` GPU evidence is user-reported.
