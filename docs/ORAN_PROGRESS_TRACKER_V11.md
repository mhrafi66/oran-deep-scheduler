# O-RAN Phase IV implementation tracker — v1.1

| Milestone | Status |
|---|---|
| R/S/W/X/P/T frozen Phase IV definitions | FROZEN |
| Corrected Sionna/causal packet/HARQ foundation | REDUCED PHY ACCEPTANCE |
| S/W/X/P/T sampled real-PHY positive timely delivery | GPU PASSED |
| Native physical trajectories and 21x44 completed return targets | ACCEPTED |
| W v0.7 real-return actor update | GPU PASSED |
| W v0.8 21-cell x 44-value critic | GPU PASSED |
| W v0.9 learned-value carryover/adaptive V-MPO/resume | GPU PASSED |
| W v1.0 21x43 service dual update and publication next cohort | GPU PASSED |
| W v1.1 held-out matched evaluation and strict resume equivalence | **CPU CODE VERIFIED; GPU PENDING** |
| W full cohort length / 21 active cells / latency | NOT YET VERIFIED |
| S complete MPO twin full-allocation Q + physical training | PENDING |
| X goal/bundle/residual native prefix PPO | PENDING |
| P causal belief + Expert Iteration teacher/student | PENDING |
| T exact-cardinality joint PPO with shared encoder | PENDING |
| R corrected full-scale readiness | PENDING |
| All six independent GPU/Slurm training harnesses | PENDING |
| GPT-6 Astra adversarial code audit | **MANDATORY GO/NO-GO BEFORE FULL-SCALE** |
| Six independent full-scale Slurm campaigns | **BLOCKED** |

No evidence yet proves that W is better than the corrected reported-CSI PF
baseline or better than its initialization on held-out physical scenarios.
All 11-TTI results used a reduced 18-PRB simulation with 3 active cells and
2 UEs per active cell (21 declared BSs). The full frozen 4,624-TTI cohort and
21-active-cell scale are still future acceptance gates.
