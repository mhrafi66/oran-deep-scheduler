# Architecture R — Bounded three-cell/two-UE physical PPO training

**This is an unvalidated GPU integration.** The previous 30-episode PPO training used 1 UE in 1 cell with 20 silent cells; this instead uses the previously validated 3-cell, 2-UE-per-cell reduced-band competitive scenario, with freshly sampled physical channels per episode. It keeps the existing Architecture R actor, GAE, critic, optimizer, checkpoint, and physical bridge unchanged.

The 21-BS coupled PHY executes simultaneously. The 18-19 inactive cells have explicitly invalid published radio data rather than invented measurements; their critic padding remains valid. Feedback is recorded through the terminal ACK/deadline drain TTIs. **This is not fullband PF-Greedy, not time-varying CSI within an episode, and not an estimate of generalized performance.**

Starts from the 30-episode 5E2 actor/critic weights, but intentionally creates a **new Adam optimizer for the changed task**; Adam state persists and resumes within this new campaign. The original checkpoints are read-only. Warmup feedback is recorded and pre-decision cost handling is governed by the existing validated 5D2A target code.

Preflight command from CHPC repository:

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD"
python -m pytest -q tests/rl/test_phase6_r_competitive_training.py
```

Direct GPU two-episode smoke (only when holding an allocated GPU compute node):

```bash
python -u scripts/run_phase6_r_competitive_training.py \
  --episodes 2 --active-cells 3 --seed 20271190 \
  --run-dir "$HOME/ORAN_R_Competitive_Training_3cell"
```

Or run unattended with the provided Slurm script. After verified completion, resume to a larger cumulative episode count using `--resume`; change neither `--active-cells` nor `--seed` nor initial-checkpoint contents. Use matched fixed-seed R vs PF evaluation only on newly trained model after observing training stability. **No existing 5E2 checkpoint is modified**.

Matched read-only evaluation after the competitive run has at least 2 episodes:

```bash
python -u scripts/run_phase6_r_competitive_training_eval.py \
  --scenarios 12 --seed 20290101 --active-cells 3 \
  --out-dir "$HOME/ORAN_R_Competitive_Training_Heldout_3cell"
```

The comparison is the frozen 30-episode single-cell-pretrained R (5E2), the new competitive-trained R checkpoint, and reported-CSI SU-PF. The evaluator compares full action fingerprints and packet delivery, holds seeds/traffic/actual channel fixed across policies, and excludes overlapping training seed sequences. Its default paths are separate from prior evaluation outputs. Never run it simultaneously with updates to its referenced `latest.pt` checkpoint: use a frozen copy or wait for the training job to finish.
