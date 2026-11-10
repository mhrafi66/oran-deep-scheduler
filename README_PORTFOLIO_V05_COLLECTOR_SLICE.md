# Phase-IV portfolio implementation slice v0.5 — native physical-time evidence

This is an **additive overlay** against `ORAN_PHASE4_CANONICAL_V04.zip`, not a replacement repository.

## New/modified files

- `src/oran_scheduler/rl/portfolio/physical_trajectory.py` — new pre-PHY snapshots of all five native action types; complete 21-cell [TTI,21,44] feedback collector with terminal drain and strict chronology; on-policy native differentiable replay.
- `src/oran_scheduler/rl/portfolio/world_policy.py` — exposes the *exact public* X auxiliary inputs used to sample a bundle, for native replay.
- `scripts/run_phase4_portfolio_world_smoke.py` — adds sampled-policy mode and optional real-world evidence capture, and fixes **X mistakenly receiving an empty PF shortlist**.
- `tests/portfolio/test_physical_trajectory.py` — cross-architecture recorder/replay tests, terminal/43-cost validation, X shortlist regression.

No simulator PHY or packet accounting code was modified. No frozen architecture training algorithm was changed. This is **NOT** a completed architecture-specific learner, 21-active-cell evaluation, nor GPU-tested full physical rollout.

## Apply in the CHPC canonical worktree

```
cd ~/oran-phase4-integrated
# Optional: commit previously staged v0.4 files with `git commit -m ...` first.
# Copy ZIP to your CHPC home and run:
unzip -l ~/ORAN_PHASE4_V05_TRAJECTORY_SLICE.zip
unzip -o ~/ORAN_PHASE4_V05_TRAJECTORY_SLICE.zip -d ~/oran-phase4-integrated
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
```

Only apply to the verified canonical v0.4 checkout; always review the ZIP contents before extraction.

## Real-PHY next acceptance (requires a current Slurm GPU allocation)

```
python -u scripts/run_phase4_portfolio_world_smoke.py \
  --architectures X S W P T \
  --action-mode sampled \
  --record-physical-evidence \
  --seed 20490017 --active-cells 3 --packet-bytes 64 \
  --out "$HOME/ORAN_PHASE4_V05_SAMPLED_$(date +%Y%m%d_%H%M%S).json"
```

Evidence fields distinguish new-data allocations, real delivered bytes, native genuine components, and 21-cell physical reward/cost feedback. Run only in an active GPU allocation.

## Test results in authoring container

`99 passed, 3 skipped` on CPU. The skipped tests need CUDA/Sionna. The real-PHY sampled command is **not yet executed**, and the new physical-time records are not yet wired to MPO/V-MPO/PPO/Expert Iteration updates. That is the next training slice.
