# O-RAN Phase IV Portfolio — Canonical Handoff

## Canonical development location

~/oran-phase4-integrated

Git history originates from:
~/oran-deep-scheduler-unified

The integrated tree was created from the original repository
and upgraded using the corrected Architecture R foundation,
the v0.3.1 portfolio, and the v0.4 learner changes.

## Frozen architectures

R: Relational Parallel — prefix-state primal-dual PPO
S: Conditional Joint-Value — sampled MPO, twin joint-Q
W: Whole-Group Parallel — V-MPO, 1013 group actions
X: Packet-First Completion-Bundle — prefix-state PPO
P: Causal-Plan — Expert Iteration, causal planning
T: Completion-Aware Shortlist Hierarchy — joint PPO

Source of architectural truth:
ORAN_Phase_IV_Architecture_Finalization_2026-11-03.pdf

## Scientific requirements

- Original-packet timely completion, with causal ACK feedback
- Full admitted-demand and 43-per-cell constraint accounting
- Causal reported CSI; no hidden future-channel leakage
- Corrected deadline-tail service and PHY RE accounting
- Independent simulator, GPU, RNG, checkpoints and Slurm
  job for each of the six architectures
- Fair comparisons on matched held-out scenarios
- Reported-CSI SU-PF is not Nokia's full PF-Greedy baseline

## Confirmed historical validation

v0.3.1: 72 tests and five real-Sionna integration smokes.
All five untrained greedy policies delivered zero bytes.
v0.4: five GPU learner-gradient acceptance results, each
with one optimizer update, changed parameters, finite
gradients and matching native replay log probabilities.

These checks do not establish full physical-time learning,
complete native algorithm training, or performance gains.

## Next development milestone

Audit the v0.4 learner cores and connect them to:
physical-time trajectories, packet completion rewards,
43-dimensional cost feedback, architecture-specific learning,
resumable checkpoints, and independent training runners.

Before full campaigns, establish sampled legal allocations,
positive timely completion controls and real GPU optimizer
updates using physical-return-derived training signals.

Preserve R rescue history and all corrected PHY assumptions.
