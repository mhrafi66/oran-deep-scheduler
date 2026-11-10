# ORAN Phase IV — v1.2 status and hard gates

| Milestone | Status |
|---|---|
| Six frozen architecture designs | Complete |
| Corrected 21-cell-capable physical/packet foundation | Reduced PHY acceptance only |
| S/W/X/P/T sampled native physical service | GPU passed |
| Shared native trajectory, complete cohort physical returns | GPU passed |
| W V-MPO actor, 44-output network critic, adaptive eta/alpha | GPU passed bounded |
| W 43 service costs, four-cohort dual update, resume | GPU passed bounded |
| W v1.1 held-out greedy evaluation | **FAIL: no grants across 4 seeds** |
| W v1.2 exact masked greedy argmax audit | CPU passed, GPU pending |
| X v1.2 physical-return 16-component PPO actor smoke | CPU passed, GPU pending |
| X augmented-prefix network critic and sustained training | Pending |
| T exact subset + allocator prefix PPO | Pending |
| S twin-Q 32-proposal MPO replay learner | Pending |
| P 128-particle causal Expert Iteration | Pending |
| R corrected independent model and test | Pending |
| Six independent campaign runners and 21-active-cell validation | Pending |
| **GPT-6 Astra adversarial full-source audit** | **Mandatory before campaigns** |
| Full-scale six-model Slurm training | **BLOCKED** |

Greedy zero grant is **not** a successful trained deployment; do not equate
nonzero stochastic service or parameter drift with actual algorithmic improvement.
