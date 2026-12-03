# Architecture X greedy STOP collapse: causal verdict

Source under study: integrated checkout `2a89c67b…3cee`. The repaired checkout is `a5fb4e9c…1b86`. All measurements below
were made on CPU (Torch 2.13.0, Sionna 2.0.1, one thread) with the canonical temporal configuration: 2 controlled cells
in the 21-cell frame, 12 UEs, 18 RBGs, 16 physical TTIs per cohort and 128-byte packets. No CUDA run was made. The
evidence files are listed in `EXPERIMENTS.json`.

## Verdict

1. **The greedy outcome after training is a random variable of the training run, not a property of the critic.**
   The experiments held the initial actor, critic, physical world and duals fixed and changed only the behavior-sampling
   seed. Under those conditions, the first native PPO update moved the residual STOP margins of a fixed 32-state panel by
   −0.0002 ± 0.0095 (mean ± sd over 8 replicates); 5 of the 8 moved toward STOP. Centering the advantages and using a
   random unscaled critic both left this spread unchanged (sd 0.0077 and 0.0066).

   The size of one update matters here. The panel's initial residual margins average −0.0186 and its goal margins
   +0.0066, so a few updates in a consistent direction are enough to empty or fill every greedy decision.

2. **The update direction carries no measurable learning signal at this scale.** Six independent first-epoch PPO
   gradients from the same policy had mean pairwise cosine −0.14 (sd 0.50). The unbiased estimate of
   ‖E g‖² / E‖g − E g‖² per 16-TTI cohort was ≤ 0. The exact sign-flip test of direction agreement gives p = 0.97.

   Within a single cohort, two halves of the TTIs often agree (cosine 0.3–0.5), including for replicates whose updates
   point in opposite directions. Consecutive TTIs share overlapping λ-returns and queue states, so one cohort is close to
   a single sample of the update direction.

   With the 2a89 critic the advantages are essentially the network λ-returns: the zero-initialized head cannot fit
   in four cohorts at the 1/1024 output scale. Every decision of a TTI therefore receives the same scalar, and decisions
   within a TTI are not credited separately.

3. **The STOP pathway turns this noise into all-or-nothing greedy behavior.** One shared 64-dimensional residual STOP
   vector and one scorer produce the STOP logit of every band and stage. One STOP embedding produces the STOP logit of
   every goal call. A shared drift of order 0.005 per update therefore moves every greedy STOP margin together.

   Adam normalizes the step of each parameter, so the step size does not shrink when the gradient is mostly noise. The
   trust guards bound the sampled policy (KL ≤ 0.42 per world, |log ratio| ≤ 0.2). They do not bound argmax flips, which
   need logit changes of order 0.01.

4. **The six-seed CPU comparisons have one training run per arm.** All six evaluation seeds score the same trained
   policy, so their agreement in sign is not replication of the training effect.

   This harness reproduced the canonical candidate (2a89, native seed) exactly: pilot 22490017 greedy 18 packets with
   1,450 assignments, and 22491026 13 with 1,031. Re-running the same source and configuration with a second behavior
   seed sent the panel in the opposite direction:

   | Replicate | Residual STOP margin after 4 cohorts | Goal margin after 4 cohorts | Goal path |
   |---|---|---|---|
   | Native seed | −0.0132 | −0.0047 | goal path activated |
   | Behavior offset 1 | −0.0462 | +0.0110 | goal path kept at STOP |

   On the eight matched seeds, mean greedy timely delivery was:

   | Split | Initial | Native seed | Behavior offset 1 |
   |---|---|---|---|
   | Pilot | 31.83% | 24.85% | 33.35% |
   | Fresh | 39.53% | 30.20% | 35.68% |
   | Confirmation | 36.10% | 26.85% | 27.63% |

   Both replicates fall below the initial actor on the fresh and confirmation seeds. With two replicates that is
   suggestive, not established.

   The −10.5 / −7.9 pp candidate result is therefore one draw from the training-noise spread and is not attributable to
   the critic change.

5. **CPU and CUDA differ in initial weights and sampling streams, not in inference numerics.**
   - **Initial weights.** `initialize_phase4` runs on the parameter's device, so a CUDA run starts from different
     orthogonal draws than a CPU run with the same seed.
   - **Sampling streams.** `policy_generator` creates `torch.Generator(device=…)`, so CUDA draws different behavior
     samples for the same seed. Point 1 shows that the sampling stream alone flips the drift direction.
   - **Inference.** For identical weights and inputs, greedy decisions are device-invariant wherever |margin| exceeds
     the floating-point difference. The archived CUDA-trained actor evaluated on CPU gives zero assignments here as
     well (panel: goal margin +0.0705, residual +0.0179, all STOP), consistent with the earlier migration-parity
     evidence.

   No numerical nondeterminism is needed to explain the discrepancy. A device-matched GPU control (CPU initial weights
   and CPU sampling streams on CUDA) is packaged to measure the remaining floating-point effect directly.

6. **Goal-level and residual-band STOP fail separately, and service depends on the residual path.** At the canonical
   CPU initialization, greedy chooses goal STOP on all 14 genuine goal calls of the panel and a UE on all 1,026 genuine
   residual band calls, so all service comes from the residual path.

   Across the archived histories, the first STOP crossings on the panel occur at the first accepted Adam step:
   - e4b8 CPU retrain: 14 residual STOPs after step 1.
   - 38cb CPU retrain: 8 after step 1 and 47 after step 2.
   - 2a89 native replicate: 71 after cohort 0.
   These are transient on CPU. The historical CUDA actor ends with every goal (+0.07) and residual (+0.018) margin on
   STOP.

   Goal-level STOP alone does not remove service. Zero service requires residual-band STOP. The first CUDA crossing step
   is unknown, because the job-16852770 step files were not available; `chpc_x/collect_x_history.sh` and
   `chpc_x/x_history_probe.py` locate it from the CHPC copy.

## Repair implemented: evidence-gated native PPO (`src/oran_scheduler/rl/portfolio/x_evidence_gate.py`)

The X learner collects the cohorts of one gate block (6 by default) under the unchanged policy and computes each
cohort's native first-epoch PPO gradient. It applies the native clipped PPO epochs to the pooled block only when the
unit directions agree beyond an exact sign-flip test at α = 0.05. Otherwise the actor and its Adam state are left
untouched; the critic is fitted every cohort as before.

Unchanged: STOP support, masks, conditional likelihoods, rewards, the PHY, the trust guards and the greedy decoder.
Without the `x_update_gate` key the learner is the native one bit for bit. The test is exactly calibrated for symmetric
noise: 12 rejections in 400 at nominal 1/32. It opens on consistent evidence in either direction and then learns STOP or
ADD as measured (tests). On the six real first-update gradients it stays closed (p = 0.97).

In closed loop on the canonical geometry, six real training cohorts with different cohort seeds gave pairwise gradient
cosines from −0.85 to +0.83 (mean −0.148). The observed statistic was the smallest of all 32 sign patterns, so p = 1.0
and the actor was left unchanged. A tiny-world run interrupted inside a gate block and resumed reproduced the
uninterrupted run field by field: learner state, Adam, RNG, duals and all ten cohort reports. Both of its gate decisions
also withheld (p = 0.75 and 0.81), so that resume check covers the withholding path, not a resumed pooled update.

This repair removes the mechanism of noise-driven collapse. It does not create learning signal. Whether X can learn to
improve timely delivery is decided by whether the gate opens and helps when more cohorts accumulate evidence, which the
bounded GPU experiment tests.

## What remains unproven

- Learning gains under the gate at any scale (CPU closed-loop results: `ACCEPTANCE_CPU.json`).
- The first historical CUDA crossing step: the files exist only on CHPC.
- The size of the CUDA floating-point effect on training trajectories, as opposed to the init and sampling-stream
  effects: measured by the packaged device-matched control.
