# Phase IV v0.8 — W causal network value critic (bounded acceptance)

**Status: implemented and CPU-tested; real Sionna GPU acceptance NOT YET RUN.**

This is a focused additive slice, **not** complete W V-MPO training or proof of scheduler improvement. Architecture R/S/W/X/P/T and their frozen learning algorithms are unchanged. `~/oran-phase4-integrated` remains the canonical Git worktree.

## Added

- `w_value_critic.py` compiles **pre-PHY public state** from all 21 physical cells, all 40 admitted UE slots, original UE masks, masked EDF/history/report edges, UE-pair summaries, all RBGs and cell-global context. Explicitly no hidden current H, future ACK, or hindsight queue features. Compact per-cell feature shape `[40,49]` is a bounded representation and must be audited against the final V64 architecture before full training.
- A 44-component **training-only** critic predicts one useful-return component and 43 per-original-demand service constraints for each of the 21 cells. It includes masked 40-UE relational attention and two cross-cell attention blocks, initializes the head to zero, and uses a fixed x1024 *loss-only* scale. Output remains in original physical reward/cost units.
- The existing corrected physical-world smoke can opt in to capture causal full-pool value frames at every physical TTI, including warmup and ACK/deadline drain. This changes no default API behavior.
- New `run_phase4_w_value_acceptance.py` collects one *completed* sampled W Sionna cohort, freezes **pre-update** value predictions, computes real 21-cell component GAE, performs **one** on-policy W V-MPO actor update using that frozen value timeline, then **one** 44-component value MSE optimizer update against real physical GAE targets. It exports a JSON report and `.pt` checkpoint of actor, reference, critic, optimizers, duals and RNG. Full replay/resume equivalence remains unproven.

## Why the new critic must not cause lookahead

The value model sees only `state.tensors` from `network.states` **before** `network.step`. Those tensors are causal public observations. The first complete-cohort training targets are computed after all ACK/deadline events resolve, but only *then* used for offline value training. Old behavior advantages are calculated from the **frozen, pre-rollout** critic snapshot, never recalculated from a value model updated on the same cohort.

## Important limitations and unresolved gates

1. The first run starts from a deliberately zero-initialized critic. Its **first actor update is therefore still a zero-value cold start**, although it uses the actual frozen model value timeline API. The critic is trained at the end of this cohort. To demonstrate learned-value feedback, subsequent *fresh* on-policy cohorts must use its updated predictions.
2. W's V-MPO E-step temperature optimizer (eta), M-step KL multiplier optimizer (alpha), multi-epoch/minibatch schedule, fresh independent cohorts for the **43 service multipliers**, and **resume-equivalence** tests are not implemented by this slice. The initial service duals are zero (labeled diagnostic).
3. The condensed critic input is a first-pass full-pool V64-style value representation, not a verified exact frozen 56-page design implementation. It still needs 21-cell/full-band profiling, masked-UE and causal audit, and comparisons to alternative critic designs.
4. The current smoke is only 3 active / 21 declared cells, 18 RBs and 11 TTIs, not a 21-active full-band benchmark. A handful of successes is not a learning curve.
5. The **GPT-6 Astra adversarial source audit is mandatory** before launching six independent full-scale Slurm architecture jobs; no smoke result bypasses it.

## On CHPC GPU, after patch + CPU tests

```bash
cd ~/oran-phase4-integrated
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
squeue --me
nvidia-smi
OUT="$HOME/ORAN_V08_W_VALUE_$(date +%Y%m%d_%H%M%S).json"
set -o pipefail
python -u scripts/run_phase4_w_value_acceptance.py \
 --seed 20490017 --active-cells 3 --packet-bytes 64 --out "$OUT" \
 2>&1 | tee "${OUT%.json}.log"
```

A passing run prints `W_21_CELL_CAUSAL_VALUE_UPDATE`, `W_V08_ACTOR_REAL_RETURN_UPDATE` and `W_V08_COMPLETE`. Provide the log and JSON. Keep the `.pt` checkpoint private until its schema is reviewed; don't load untrusted checkpoints with unrestricted pickle.
