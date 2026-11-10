# O-RAN Phase IV portfolio v0.4 — native action replay and learner mathematical cores

**Cumulative overlay for the corrected Nov 9 CHPC simulator.** Supersedes v0.3;
includes the W CUDA integer-rank fix. Do **not** interpret this as five completed
Phase IV training campaigns or launch six full-scale Slurm jobs from it.

## What v0.4 actually adds

- `learning_core.py` — separately specified learning calculations:
  - **S** scalar network Lagrangian from raw 21-cell physical event components;
    independent twin-Q one-step Bellman/terminal target, target Polyak update,
    MPO candidate E-step and projection, reference-prefix masked KL.
  - **W** full-world V-MPO elite weighting, a shared advantage scale, positive
    temperature objective and fail-closed zero-return-contrast handling.
  - **X** physical-TTI-normalized clipped PPO using its **16 native components**
    (four goal, four bundle, eight residual), with true genuine-action masks.
  - **P** independent-validation teacher weights and whole-trace student
    distillation; observation-only 44-component value supervision.
  - **T** exact-subset PPO logp jointly with the eight true allocator stage
    ratios, one shared physical-TTI denominator, entropy and masks.
  - All architectures: C4 reward/cost scalarization; C6 projective dual update
    requires **four fresh closed cohorts**, no replay/imagined costs.
- `replay.py` — exact, differentiable teacher-forced replay of the **native**
  S/W/X/P/T actions, preserving UE IDs and physical allocation. It expressly
  does not infer action likelihood from the many-to-one final PHY allocation.
- `tests/portfolio/test_learning_core.py` and `test_replay_learning.py` —
  gradient-sign, finite-target, dimensions, replay, actor update, exact KL,
  forced-component and no-signal regression tests.
- `scripts/run_phase4_portfolio_learning_acceptance.py` — an optional CUDA-only
  diagnostic with **one synthetic-score autograd/Adam step per actor**, and S
  21-cell joint-Q gradient. It is **not physical reward training**.
- The previous v0.3 actors/physical bridge/world smoke and the validated W
  CUDA dtype hotfix are included unchanged.

## Local verification performed in this response

On the complete extracted corrected Nov 9 repository plus v0.4 overlay:

```
88 passed, 3 skipped in 4.23s
```

Command:

```bash
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/scripts:$PWD"
OMP_NUM_THREADS=4 python -m pytest -q tests/portfolio \
  tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
```

Also ran a 21-cell full-pool `JointNetworkQ` forward/backward on the original
production regression fixture (finite scalar Q; nonzero model gradients).
**No GPU, installed Sionna PHY, rollout-collector, independent belief calibration,
full 40-UE 21-active-cell campaign, or Slurm training was run in this local
container.** The user's previous v0.3+W-hotfix corrected-physics acceptance
completed all five untrained actors on `cuda:0`; v0.4 must preserve that result.

## Safe CHPC installation and acceptance (optional)

On allocated Notchpeak GPU node, with v0.4 ZIP uploaded to `$HOME`:

```bash
set -euo pipefail
SRC="$HOME/oran-phase4-portfolio-v03"
DST="$HOME/oran-phase4-portfolio-v04"
test -d "$SRC" && test ! -e "$DST"
cp -a "$SRC" "$DST"
cd "$DST"
unzip -q -o "$HOME/ORAN_PhaseIV_Portfolio_LearnerCores_v0_4.zip"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=4
python -m pytest -q tests/portfolio \
  tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
python -u scripts/run_phase4_portfolio_learning_acceptance.py \
  --device cuda:0 --out "$HOME/ORAN_PORTFOLIO_V04_LEARNING_ACCEPTANCE.json"
```

The CUDA acceptance uses a source fixture, **not actual packet returns**. It
checks replayability and differentiated optimizer steps, NOT training quality.

## Still missing before full-scale training or Astra readiness

1. **Common real-physical replay/rollout collector** for all five actors;
   native action/probability records, delayed ACK physical reward components,
   intact reported state and correct physical-time termination.
2. **Architecture-specific complete training loops**: S 8192-world-transition
   replay + independent target-Q + sample MPO + full-pool 21-cell Q; W real
   component V and V-MPO updates; X full-pool prefix V/GAE/PPO; P independent
   causal belief particles, search/validation teacher, student iteration and
   evaluation; T shared E64-59 + pre/post-selection full-pool critic and PPO.
3. End-to-end online dual schedule, resume/checkpoint optimizer/RNG,
   controlled 21-active-cell 40-UE simulator support, and six **independent**
   full-scale Slurm job scripts and budgets.
4. Independent Astra code/PHY audit then frozen-source full campaign; keep
   final test seeds untouched until after training.

**Known research warning:** The five v0.3 untrained greedy actors completed the
GPU PHY smoke but delivered zero bytes in that one scenario. Merely obtaining
finite gradients does not ensure a usable policy. Real feedback and nondegenerate
exploration must be demonstrated before any lengthy GPU training.
