# O-RAN portfolio — checkpoint v1.0 (local implementation, GPU pending)

| Component | Status |
|---|---|
| Six frozen designs R/S/W/X/P/T | COMPLETE design only |
| Corrected Sionna, causal CSI, packet/HARQ accounting | Validated reduced GPU environment |
| S/W/X/P/T sampled 3-active-cell service | Five passed on GPU; NOT trained |
| Native physical trajectories, 21x44 feedback and cohort returns | v0.5/v0.6 CPU/GPU acceptance |
| W real-return actor / frozen critic | v0.7 GPU PASSED |
| W 44-component causal critic | v0.8 GPU PASSED |
| W adaptive V-MPO eta/alpha, two-cohort resume, learned critic | v0.9 GPU PASSED; v0.9 is bounded diagnostic |
| **W 21x43 constrained, frozen-price dual update** | **v1.0 CPU PASSED; GPU PENDING** |
| W full sustained correctly scaled training/checkpoint equivalence | NOT COMPLETE |
| S true sampled MPO / twin whole-allocation Q | NOT COMPLETE |
| X prefix PPO | NOT COMPLETE |
| P causal Expert Iteration teacher | NOT COMPLETE |
| T exact fixed-k shortlist + joint PPO | NOT COMPLETE |
| R corrected full comparison/training | NOT COMPLETE |
| Independent six architecture GPU training runners | NOT COMPLETE |
| GPT-6 Astra adversarial source/method audit | **MANDATORY GATE, NOT DONE** |
| Six separate full-scale Slurm campaigns | **BLOCKED until Astra audit + acceptance** |

Keep historical frozen architecture specification and old W v0.9 checkpoint intact.
