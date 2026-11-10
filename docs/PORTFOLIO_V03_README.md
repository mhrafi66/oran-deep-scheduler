# O-RAN Phase IV portfolio integration — v0.3

**Source overlay, not a complete standalone repository.** Designed for the user's
`ORAN_CORRECTED_FULL_SOURCE_20261109_185932.zip` and the *corrected* audit
foundation. This ZIP supersedes the v0.2 overlay and contains all its sources.
It does **not** replace simulator files or Architecture R files.

## v0.3 changes

- `x_actor.py`: complete inference-time X action construction: up to four
  distinct UE packet-prefix goals; up to 24 deterministic bundle proposals per
  goal; SKIP/STOP with absorbing padding; eight residual spatial allocation
  stages; replayable exact native categorical likelihood **per goal/bundle/
  residual stage**. The output can be frozen by the existing PHY bridge.
  It requires exact visible packet-prefix bytes and explicit *published* nominal
  payload estimates; no hidden true-H or guessed completion success is used.
- `t_subset.py`: full-pool 40-UE T *prototype* now deterministically includes
  mandatory HARQ-retransmit users even if ineligible for new data. Its
  fixed-cardinality subset law remains exact over optional UEs conditional on
  forced retry membership. The downstream allocator still uses a separate R
  encoder; the final Phase-IV shared E64 selector/allocator is **not finished**.
- `world_policy.py`: common world-state to actor to PHY bridge for **S/W/X/P/T**.
  Reuses `bridge_r_action`, respects retry-first shortlisting, validates causal
  report identities, and transfers public tensors to the actor's device.
- `x_public_aux_from_state`: reconstructs exact EDF packet-prefix demand from
  `PublicCellObservation`, with nominal bytes estimated from caller-provided
  *published* per-UE reported solo rate and declared data-RE geometry. It
  explicitly refuses a missing public packet snapshot. This estimated capacity
  is *not* a calibrated transport-block outcome.
- `scripts/run_phase4_portfolio_world_smoke.py`: **untrained** real Sionna
  21-BS *coupled* PHY smoke with three active cells. Exercises all five
  actor-to-physical paths against the existing corrected reported-CSI SU-PF
  reference. **Not executed here**: requires CHPC/Sionna/CUDA.
- 11 new world/X/T tests, plus updated v0.2 physical-bridge regression.

## CPU verification

An isolated unpacked corrected repo plus this overlay produced:

```text
70 passed, 2 skipped in 3.34s
```

Command:

```bash
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=2
python -m pytest -q tests/portfolio \
  tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
```

This validates CPU actor/trace/replay, mock-freezer PHY ABI, public packet
input, rank/mask/retry/probability contracts, and existing R bridge tests.
Skipped tests are part of existing R suite. PyTorch local version 2.10.0+cpu.
All `.py` sources compiled; standalone GPU runner `--help` invocation passes.

## Isolated CHPC test instructions

Run from a CHPC terminal **on an allocated GPU**, not from a login node:

```bash
BASE="$HOME/ORAN_R_RESCUE_20261109_A"
DST="$HOME/oran-phase4-portfolio-v03"
test -d "$BASE/run/work" && test ! -e "$DST" || exit 1
cp -a "$BASE/run/work" "$DST"
cd "$DST"
unzip -q -o "$HOME/ORAN_PhaseIV_Portfolio_Integration_v0_3.zip"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=4
python -m pytest -q tests/portfolio \
  tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
python scripts/run_phase4_portfolio_world_smoke.py \
  --architectures S W X P T --seed 20490017 --active-cells 3 \
  --packet-bytes 64 --out "$HOME/ORAN_PORTFOLIO_V03_GPU_SMOKE.json"
```

The runner uses `cuda:0`, rejects existing output, creates no checkpoints,
and makes **no optimizer step**. It requires actual public packet state and
initial reported-SVD rate proxy for X. It tests the corrected service-through-
deadline and aligned 156 RE/PRB reduced-band physics only. Its reported-CSI
SU-PF comparator is **not** Nokia's full MU PF-Greedy.

## Current architecture status (not full training ready)

| Architecture | Action / probability law | World-to-PHY | Full trainer |
|---|---|---|---|
| R | Existing prefix PPO | Existing corrected | Existing reduced campaign only |
| S | Exact interleaved conditional trace | Source added; GPU pending | **Missing** twin-Q replay / complete MPO runner |
| W | 1,013 whole-group options, exact categorical trace | Source added; GPU pending | **Missing** V-MPO collector/value/dual |
| X | Four goals + bounded bundles + residual trace | Source added; GPU pending | **Missing** full-pool V64 / physical GAE / prefix PPO |
| P | Causal boundary + conditional student | Student source added; GPU pending | **Missing** calibrated belief/planner/expert iteration |
| T | Exact optional k-subset law + forced retry + R allocator prototype | Source added; GPU pending | **Missing** shared E64 / joint selector+allocator PPO |

## Next milestone

1. Run v0.3 in an **isolated** CHPC copy; fix only demonstrated
   contract/causality/PHY integration violations (not generic RL tuning).
2. Implement the remaining five complete actor-critic training runners,
   rollout/schema/checkpoint systems, plus a 21-active-cell full-pool
   physical workload. Preserve separate algorithmic contracts.
3. Perform Astra independent six-architecture source/gradient/PHY audit.
4. Freeze code, run full-scale Slurm campaigns on independently allocated GPUs,
   and evaluate only after training with matched held-out seeds.

**Do not submit full-scale training or interpret random-weight smoke results as
scheduler performance evidence.**
