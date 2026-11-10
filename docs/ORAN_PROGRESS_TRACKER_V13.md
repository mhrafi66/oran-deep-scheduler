# O-RAN Phase IV status — v1.3 (2026-11-10)

| Milestone | Evidence / status |
|---|---|
| Frozen six-architecture designs | Complete, no action-space override |
| Corrected 21-cell-capable Sionna/packet/ACK foundation | Reduced active-cell GPU acceptance; full 21-active-cell untested |
| S/W/X/P/T sampled physical feedback | All five positive, GPU passed |
| Full-cohort original-packet physical returns and native trace replay | GPU passed bounded |
| W bounded V-MPO, full-pool critic, temperature/KL, 43 service duals, resume | GPU passed bounded |
| W held-out GREEDY comparison | FAIL: 0 assignments across four matched seeds |
| W v1.2 exact greedy diagnosis | Confirmed 378/378 legal RBG decisions per scenario choose empty; mean p(nonempty) about 0.74; empty logit margin worsened after short training |
| X native 16-component physical-return PPO | GPU passed one actor step, 77 tensors changed |
| **X full-pool 16-stage causal prefix critic** | **v1.3 CPU 133 tests passed/3 skipped; GPU acceptance pending** |
| X repeated cohorts, 43-cost duals, checkpoint/resume and matched eval | Pending |
| T exact-subset + downstream hierarchical PPO | Pending |
| S twin joint-Q sampled MPO/replay | Pending |
| P causal 128-particle Expert Iteration | Pending |
| R corrected independent training readiness | Pending |
| Six independent 21-active-cell training runners | Pending |
| **GPT-6 Astra adversarial source audit before full-scale launch** | **HARD GATE** |
| Full-scale independent Slurm campaigns | BLOCKED |

Pilot results are not a leaderboard. Greedy W remains a failure and may require
better optimization/bootstrapping, but forcing nonempty actions would invalidate
its frozen policy and should not be used as a hidden fix.
