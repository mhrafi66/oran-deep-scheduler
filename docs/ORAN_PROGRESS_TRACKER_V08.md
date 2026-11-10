# Phase-IV 6-architecture progress (v0.8)

| Gate | State | Evidence |
|---|---|---|
| Phase-IV six frozen designs | DONE | R, S, W, X, P, T; four distinct learners |
| Corrected simulator + native actors | REDUCED PHY PASS | Corrected Sionna 3-active/21-declared cells |
| v0.4 native learner-gradient diagnostics | PASS | Five CUDA gradient checks, not physical learning |
| v0.5 native action + physical trajectory | PASS | Causal native traces and physical feedback |
| v0.6 completed-cohort physical targets | PASS | CPU tests + five GPU untrained sampled runs |
| Five sampled physical service controls | PASS | X 256, S 512, W 320, P 448, T 448 timely bytes; SU-PF 832 |
| v0.7 W physical actor V-MPO acceptance | GPU PASS | 58 actor parameter tensors changed, KL ~6.75e-5; zero critic baseline |
| v0.8 W 21-cell/44-component value critic | CPU PASS; GPU PENDING | Full-pool causal capture, frozen GAE, real-target one-step MSE |
| W complete V-MPO training | NOT DONE | Learned-value fresh cohorts, eta/alpha duals, 43 service prices, resume |
| S full twin-Q sampled MPO | NOT DONE | Full joint-action replay and target twins |
| X prefix-state PPO | NOT DONE | Goal/bundle/residual prefix critic |
| P causal Expert Iteration | NOT DONE | Calibrated belief, nonclairvoyant teacher |
| T joint exact-subset PPO | NOT DONE | Shared-encoder 40-to-10 selector + R allocator |
| R corrected full-scale campaign | NOT DONE | Retain in six-job fair comparison |
| Six independent GPU job runners and resume | NOT DONE | One simulator/GPU/checkpoints per architecture job |
| GPT-6 Astra adversarial pre-training audit | **REQUIRED; NOT DONE** | Full code and experiments, masks, reward, PHY, replay, comparability |
| Full-scale 6-job Slurm submission | **BLOCKED** | Cannot proceed before audit and acceptance gates |

*Tracker distinguishes implemented and CPU-tested from GPU-validated and scientifically trained.*
