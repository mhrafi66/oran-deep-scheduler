# Phase IV Portfolio v0.7 — W real-return V-MPO actor update (bounded acceptance)

**Scope:** Adds one REAL packet/HARQ physical-feedback-driven actor optimizer update for Architecture W. The six designs remain frozen. W is still **V-MPO**, not PPO; R, S, X, P, T code is unchanged except for an opt-in trajectory return on the shared smoke function.

## Why this slice matters

Earlier v0.4 learner checks optimized synthetic diagnostic `-logp`. The five v0.6 sampled actors all generated successful decoded original packets, but had not yet performed a gradient step using those physical outcomes. v0.7 closes that gap **for the W actor alone**.

1. Collect one complete three-active-cell / 21-declared-BS Sionna cohort with W's *sampled* 1,013-subset action law. Save native pre-PHY 18-RBG traces, actions, masks, published causal observations, and behavior log probabilities.
2. Wait until the world ends and the packet/ACK drain is complete; verify all 21 cells' physical feedback and original-packet reward ledger.
3. Compute the all-21-cell physical-time component GAE, with zero dual prices and an explicitly opted-in **zero observation-value baseline** as a diagnostic, not as a learned critic.
4. Treat each controlled **world physical TTI** as one V-MPO training sample. Replay its joint trace log probability by summing 18 categorical terms across all controlled cells. Select the best half of world-TTI advantages; fit selected complete traces with V-MPO exponential weights.
5. Check exact KL on the saved categorical legal masks against the frozen behavior actor; fail on invalid action, mutated mask, changed behavior log probability, no return contrast, or zero gradient.
6. Take **one** Adam step; save JSON evidence and a `.pt` state/optimizer/RNG snapshot for audit. Do not interpret this as improved performance.

## What is not finished

- W's **learned 44-component full-pool 21-cell observation-value critic**, full frozen-value GAE, full MPO E-step eta optimization, M-step KL-alpha dual update, minibatch epochs, checkpoint *resume-equivalence*, full training cohorts and repeated seeds.
- S twin full-allocation Q and sampled MPO, X prefix PPO critic, P causal teacher/Expert Iteration, T shared-encoder exact-subset hierarchical PPO.
- Full 21-active-cell / 100 MHz PHY scalability, true reported-CSI variation, comparative performance, and production timing.

**This test MUST NOT be used as the six-model training campaign.**

## CHPC GPU acceptance

From inside an active `soc-gpu-np` GPU allocation:

```bash
cd ~/oran-phase4-integrated
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py

RUN_ID="$(date +%Y%m%d_%H%M%S)"
python -u scripts/run_phase4_w_real_return_update.py \
  --seed 20490017 --active-cells 3 --packet-bytes 64 \
  --out "$HOME/ORAN_V07_W_REAL_RETURN_${RUN_ID}.json" \
  2>&1 | tee "$HOME/ORAN_V07_W_REAL_RETURN_${RUN_ID}.log"
```

Collect `.json`, `.log`, and `.pt` output. The output should report W actual packet delivery, native sampled world TTI count, elite sample indices, finite positive gradient, changed parameter tensors, and exact reference KL before/after. Values are *not* predicted here. Avoid submitting a large campaign until review.

## Design audit gate

**Mandatory GPT-6 Astra adversarial review immediately before full-scale six-job Slurm submission.** Provide the exact frozen repository commit and entire source, test outcomes, v0.7+ later GPU logs, Phase IV PDF, all six model-specific algorithm contracts, six single-job configs/Slurm files, completed-cohort and checkpoint/resume evidence, and benchmark acceptance criteria. The Astra review must verify scientific validity and independent state/seed/job isolation; it is **not** satisfied by finite gradients or smoke tests.
