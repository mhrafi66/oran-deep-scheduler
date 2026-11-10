# Phase IV v1.0 — W's frozen 43-constraint service prices

**Prerequisite:** v0.9 adaptive W V-MPO code committed and passing tests. This is an ADDITIVE small experiment, not a rewrite of the existing full repo.

## What changed

1. `Phase4DualController.initialize_frozen`: validated one-shot publication of a 40-UE + 3-class per-cell vector with a version. The existing world freezes this value at reset and rejects intra-cohort changes.
2. `evaluate_portfolio`: optional 21x43 frozen prices. Public actor/critic observations now see the SAME actual price vector used by completed physical return scalarization. Ordinary untrained smoke keeps zero prices.
3. `w_service_duals`: bounded projected dual step, initially 0.1, learning rate .01, clip [0,20]. Exactly 4 fresh independent complete evaluation trajectories at a frozen generating actor are required. No replay or Q approximation for this step.
4. `run_phase4_w_constrained_cohorts.py`: new, separate v1.0 bounded runner. Reuses W v0.9 adaptive V-MPO actor and 44-output full-pool critic. It collects fresh real-world cohorts; after completing training cohort 4 it performs four independent SAME-ACTOR full-physical evaluations, updates 21x43 service prices and saves their provenance. The next training cohort sees the new prices. All model, optimizer, RNG and dual-evaluation states are checkpointed and restored.

## Important scientific limits

- This run is deliberately tiny: reduced 3 active cells, 18 PRBs, 2 UEs per active cell, 11 physical TTIs per cohort. It is NOT the intended 4,624-TTI full-size 21-active-cell experiment.
- Constraint targets in overloaded regimes may be infeasible. Positive multipliers or decreasing loss do not establish satisfaction.
- Four fresh dual-evaluation cohorts are TRAINING-TIME evaluation seeds, never the final held-out test set.
- Performance improvement, exact replay-resume equivalence, full 21-cell load and deployment latency are not yet validated. Do not submit full-scale jobs.
- W remains on-policy V-MPO; this code does not introduce PPO for W or modify S/X/P/T algorithms.

## CHPC commands

Inside active GPU allocation after installing and testing:

```bash
cd ~/oran-phase4-integrated
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
RUN_DIR="$HOME/ORAN_V10_W_$(date +%Y%m%d_%H%M%S)"
set -o pipefail
python -u scripts/run_phase4_w_constrained_cohorts.py \
  --run-dir "$RUN_DIR" --episodes 1 2>&1 | tee "$RUN_DIR.first.log"
python -u scripts/run_phase4_w_constrained_cohorts.py \
  --run-dir "$RUN_DIR" --episodes 4 --resume 2>&1 | tee "$RUN_DIR.dual.log"
python -u scripts/run_phase4_w_constrained_cohorts.py \
  --run-dir "$RUN_DIR" --episodes 5 --resume 2>&1 | tee "$RUN_DIR.after_dual.log"
```

Expect `W_V10_43_COST_DUAL_UPDATE` at cohort 4; episode 5 should record `frozen_service_duals.version == 1`. Collect both JSON, log and checkpoint before further changes.
