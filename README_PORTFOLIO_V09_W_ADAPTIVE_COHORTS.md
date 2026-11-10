# Phase IV v0.9 — W1 adaptive V-MPO, fresh learned-value cohorts (bounded)

**What is new:** Native 1,013-group W policy, true physical-time 21-cell cohort returns, learned full-pool `[21,44]` value baseline reused on subsequent *fresh* rollouts, separate positive V-MPO E-step temperature `eta` and M-step KL multiplier `alpha`, exact old-policy categorical KL, and trust-budget rejection with optimizer-state rollback. This preserves the frozen **V-MPO** choice, not PPO.

**Critical distinction:** The physical simulator already passed 5/5 sampled S/W/X/P/T integration smokes. v0.7 proved W could take an actor step with zero baseline. v0.8 proved one on-policy actor step and a 44-component 21-cell critic gradient from real Sionna events. v0.9 attempts **multiple fresh cohorts using the learned critic on cohort 2 and later**, with full actor/critic/eta/alpha optimizer states and RNG saved at each completed-cohort boundary.

**Not full constrained training:** The Phase-IV 43 service multipliers remain explicitly **zero** in this bounded driver. They must later be updated from four completed independent cohorts and made visible via the correct public actor/critic features. The 11-TTI, three-active-cell experiment is not the final 4,624-TTI cohort, 21-active-cell or 100 MHz benchmark. An ordinary v0.9 `W_V09_COMPLETE` message proves only bounded implementation acceptance, not convergence, improved delivery, fairness, full end-to-end reproducibility or completion of W's final Phase-IV campaign.

**The V-MPO mechanism:** A complete physical TTI (all actor-controlled cells' 18 categorical group choices) is **one** return-labeled sample. Top-half world scalar GAE advantage sampling and a positive softplus temperature provide elite weights. The actor fits the complete group action trace with exact masked reference KL; it does not learn a Q-function or apply PPO clipping. The E-step temperature minimizes the V-MPO log-mean-exp dual; the M-step KL penalty increases when the measured reference KL is over budget. If the post-update reference KL exceeds `0.02` per active cell, restore actor parameters **and Adam moments**, reject the action step, and report rejection. Old action legality/mapping/likelihood is rechecked against the exact saved trace **before** updating any parameter.

**GPU instructions (inside an ACTIVE Notchpeak Slurm allocation):**

```bash
cd ~/oran-phase4-integrated
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/tests/rl:$PWD/tests/simulator:$PWD/tests/portfolio:$PWD/scripts:$PWD"
python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase6_r_phy_bridge.py
squeue --me
nvidia-smi

RUN_DIR="$HOME/ORAN_V09_W_$(date +%Y%m%d_%H%M%S)"
set -o pipefail
python -u scripts/run_phase4_w_adaptive_cohorts.py \
  --run-dir "$RUN_DIR" --episodes 1 \
  2>&1 | tee "$RUN_DIR.first.log"

# Do NOT change code/config before resuming. This adds one NEW completed cohort.
python -u scripts/run_phase4_w_adaptive_cohorts.py \
  --run-dir "$RUN_DIR" --episodes 2 --resume \
  2>&1 | tee "$RUN_DIR.resume.log"

cat "$RUN_DIR/results.json"
```

The first job records `frozen_value_absmax=0` (cold-start zero value head); after an effective first critic step, the second should have a **nonzero** `frozen_value_absmax`. The latter is evidence the second physical rollout used learned values, not evidence those predictions are accurate. An `accepted:false` actor update is a deliberate trust-region rejection; the report exposes it rather than silently passing. If the second seed generates no return contrast, the update can refuse training and the last complete checkpoint remains available. Do not bypass that gate.

To resume after a terminal closes, use the exact saved `RUN_DIR` from the first run and the same source version. Checkpoints are **local trusted** files only; `weights_only=True` is used on load. `source_sha256` must match the same code. CPU unit tests include state/optimizer and RNG round trips; **bitwise GPU resume equivalence still requires a matched uninterrupted-versus-resumed campaign test** before full scale.

Next steps: prove GPU v0.9 repeated-cohort and resume acceptance; add proper four-completed-cohort 43-price updates with actor-visible lambda; complete W rollout/batching and checkpoint-equivalence tests; implement S twin-Q sampled MPO, X prefix PPO, P causal Expert Iteration, T hierarchical PPO; validate R under corrected foundation; perform the mandatory GPT-6 Astra adversarial full-source review before six independent full-scale Slurm training jobs.
