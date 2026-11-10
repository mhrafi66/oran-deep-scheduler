# Phase IV v1.2 — X native physical PPO acceptance + W greedy-empty explanation

## Verified situation

- W v1.1 four matched held-out **greedy** scenarios: zero grants and zero
  timely bytes, initial and five-cohort trained. SU-PF delivered 4480/6144.
- W stochastic deployments did deliver positive physical bytes. This is
  not contradictory: the empty group is catalogue ID 0 and can be a modal
  action while many individually lower-scored nonempty groups hold most of
  the probability mass. A CPU fixture with the frozen initializer produced
  approximately P(empty)=0.129 and nonempty collective probability=0.871;
  this fixture is NOT the actual held-out GPU trajectory.
- Do **not** add an illegal forced-nonempty action or conditional-greedy
  benchmark and claim it is W's deployment policy.

## Additive new source

1. `w_greedy_diagnostics.py` reports exact categorical empty probability,
   best legal nonempty score margin, expected group size, Shannon entropy,
   legal-action count and empty argmax per actual physical predecision state.
   It *never* modifies W logits or selects a different action.
2. `run_phase4_w_v12_greedy_diagnosis.py` examines matched actual held-out
   Sionna worlds under the saved W initial/trained policies. No optimizer,
   actor state mutation, or checkpoint overwrite.
3. `x_physical_ppo.py` performs a tightly bounded **real physical return**
   component-wise PPO step for X. A sampled **native** X goal/bundle/residual
   trace is teacher-forced and compared with its frozen behavior reference.
   All 21-cell ACK/deadline rewards and 43 costs enter physical-time GAE.
4. `run_phase4_x_v12_physical_ppo.py` runs one fresh completed 21-cell-world
   physical cohort with three active cells (default), uses 16 exact native X
   component likelihoods and writes a diagnostic model checkpoint.

## Scientific limitations

- X v1.2 uses an **explicit zero prefix-value baseline**. It is an
  actor-only physical PPO acceptance, **not** final Architecture X.
- Full X requires its augmented-prefix 21-cell 44-output critic, physical
  GAE across TTIs and undiscounted *within-TTI* prefix baselines, persistent
  optimizer state, constraint multipliers, matched evaluation and independent
  full 21-cell Slurm training.
- The single X optimizer step uses component PPO ratios; the reported
  selected-action log ratio is **not** an exact KL measurement.
- W's proposed next move depends on the GPU diagnostic: (i) no executable
  nonempty groups -> repair legality/CSI data; (ii) empty argmax with high
  nonempty mass -> policy-ranking/exploration problem; (iii) truly dominant
  empty probability -> probability collapse. Avoid guessing or silently
  altering the frozen W architecture.

## Run

Apply `apply_v12.py`, run the regression, then (GPU allocation):

```bash
OUT="$HOME/ORAN_W_V12_DIAG_$(date +%Y%m%d_%H%M%S).json"
python -u scripts/run_phase4_w_v12_greedy_diagnosis.py \
  --checkpoint "$HOME/ORAN_V10_W_20261109_233818/w_v10_checkpoint.pt" \
  --scenarios 4 --out "$OUT" 2>&1 | tee "${OUT%.json}.log"

OUT="$HOME/ORAN_X_V12_PPO_$(date +%Y%m%d_%H%M%S).json"
python -u scripts/run_phase4_x_v12_physical_ppo.py \
  --seed 20490017 --active-cells 3 --packet-bytes 64 \
  --out "$OUT" 2>&1 | tee "${OUT%.json}.log"
```

**Mandatory gate:** prior to any six-job full-scale Slurm training, use
GPT-6 Astra for an adversarial, complete code-grounded source audit. Inspect
causal CSI, HARQ/ACK reward credit, value leakage, action probabilities,
all four learner families, exact resume-equivalence and 21-active-cell PHY.
