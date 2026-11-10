# Phase IV portfolio v0.6: real physical return targets (incremental patch)

**Starting point:** canonical v0.5 CHPC integrated Git worktree, after X multi-packet EDF fix commit 996a598.
This patch does not change R/S/W/X/P/T action laws or learning algorithms. It does not
create a complete trainer. It is a separate, bounded implementation milestone.

## What is implemented

- `completed_cohort_targets`: after terminal ACK/deadline drain, derive exact undiscounted
  physical reward/cost-to-go [T,21,44] from real post-PHY world transitions.
- `network_lagrangian` with a frozen 21x43 dual snapshot; never drop inactive cells.
- `physical_boundary_gae`: optional training-only component GAE (physical gamma=1,
  lambda=.95) with required [T+1,21,44] predecision value estimates and **zero**
  post-terminal bootstrap. Does NOT substitute for R/X/T prefix-state baselines.
- Original-byte ledger reconciliation against causal ACK reward (8 bits per byte / 1e6).
- Real Sionna world-smoke records a zero-dual diagnostic return-to-go after completion,
  with explicit labels preventing confusion with live primal-dual training.

## Architecture-specific boundaries

R unchanged. S must still build off-policy complete-world replay and twin joint Q
MPO; W needs on-policy observation value and V-MPO; X needs true prefix-state
value and PPO; P needs the causal Expert Iteration teacher; T needs its final shared
E64 and exact-subset+downstream joint PPO. Nothing here collapses those learners.

## Validation

Local CPU-only suite: 105 passed, 3 skipped; no fresh GPU smoke has been executed
for this patch. User's prior X sampled v0.5 PHY smoke: 256 timely original bytes,
PF reference: 832. Four other sampled architectures still require GPU evidence.

## CHPC

    python apply_v06.py ~/oran-phase4-integrated
    cd ~/oran-phase4-integrated
    export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
    python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py

Must use a CURRENT Slurm GPU allocation for Sionna smoke.
