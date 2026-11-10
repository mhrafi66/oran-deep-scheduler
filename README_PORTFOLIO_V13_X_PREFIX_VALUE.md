# O-RAN Phase IV, v1.3 — X causal 16-stage full-pool value learner

## Why this slice exists

Architecture X's v1.2 actor can update from genuine closed-cohort Sionna ACK/deadline returns, but uses a zero-value baseline. v1.3 adds a **training-only causal 21-cell / 40-user / 44-output prefix critic**, and computes each of X's 16 component advantages from a frozen predecision stage-value snapshot. It does not alter X's deployed actor, bundle-generation proposal family, or allocation legality.

## Implementation

- `x_prefix_value.py`: builds exactly 16 predecision prefix descriptors per native X cell action. For goal-then-bundle, descriptors precede each respective action; for residual stages they precede the selected frequency decision. Only **earlier** native construction choices are reflected. The value critic combines the existing training-only 21-cell full-pool causal model and a 16-stage prefix head; outputs `[physical_TTIs,21,16,44]`.
- `x_physical_ppo.py`: accepts frozen stage-value predictions; physical-boundary component GAE uses stage-0 predictions, `gamma_phys=1`, `lambda_phys=.95`, zero terminal bootstrap. In a given cell, a stage's scalar baseline substitutes for its stage-0 baseline in the **21-cell mean**. There is no within-TTI reward or discount. Frozen 43-cost service prices are honored if supplied. The zero-baseline v1.2 API remains backward-compatible and explicitly labeled diagnostic.
- `run_phase4_portfolio_world_smoke.py`: opt-in `capture_x_value_frames=True` records prephysical all-cell causal inputs just like the independently tested W snapshot path, without affecting normal smoke/evaluation runs.
- `run_phase4_x_v13_prefix_value.py`: one real-feedback CUDA physical cohort; freezes X critic values before the PPO actor step, then trains 44-component value targets after cohort closure. Stores JSON and a `.pt` checkpoint. This is **not** a resumable training campaign.
- `test_x_prefix_value.py`: chronology/future-action nonanticipation, all-cell original demand coverage, label shapes, exact stage-baseline correction, and frozen behavior replay.

## Mandatory qualifications

1. Training-only critic is a **bounded V64-like prototype**, not a verified final frozen Phase IV shared-encoder architecture.
2. First GPU run has **zero-initialized** critic head, so frozen values should be zero. A second fresh cohort with loaded critic is required to show truly nonzero prefixes used by actor PPO.
3. Cost multipliers are **zero in this first acceptance runner**. X's full 43-service-price learner, repeated cohorts, strict resume-equivalence and matched held-out evaluation are still pending.
4. No teacher-derived packet completion reward, privileged future CSI, within-TTI physical discount, or reconstructed current-ACK input is used.
5. W's v1.2 greedy audit is a confirmed **argmax-empty failure**, not a lack of legal nonempty options; no W policy modification is hidden in this patch.
6. Before any 6-job full-scale campaign, **GPT-6 Astra adversarial code audit** is mandatory.

## GPU command (on an active Notchpeak GPU allocation)

```bash
cd ~/oran-phase4-integrated
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
set -o pipefail
OUT="$HOME/ORAN_X_V13_PREFIX_$(date +%Y%m%d_%H%M%S).json"
python -u scripts/run_phase4_x_v13_prefix_value.py \
  --seed 20490017 --active-cells 3 --packet-bytes 64 \
  --out "$OUT" 2>&1 | tee "${OUT%.json}.log"
```

Look for `X_V13_CAUSAL_PREFIX_VALUE_UPDATE`, `X_V13_REAL_PREFIX_PPO_UPDATE`, and `X_V13_ACCEPTANCE_COMPLETE`. A failure must be diagnosed, not suppressed.
