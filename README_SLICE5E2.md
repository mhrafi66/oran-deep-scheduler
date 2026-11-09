# Architecture R Slice 5E2 — Fresh-physical iterative PPO

Parent validated commit: `6913c1e`. This iteration extends the real-Sionna
single-update pipeline instead of introducing a separate PPO objective.

## Scope

- Collects **fresh on-policy** Sionna 21-cell physical episodes after every PPO
  update (1 R-controlled cell, 20 silent, 3 actor TTIs + 7 warmup/drain TTIs).
- Reseeds topology, channel and packet RNG **between episodes**; conditions
  are held **stationary within an episode**. Varied packet demands: 8/16/32 B.
- Preserves causal t-1 reports, full physical-time ACK/cost feedback, 21-cell
  frozen critic targets and legitimate stochastic-action masks.
- Uses the existing clipped PPO loss and 81-state streaming critic backward.
- Keeps **both Adam optimizer moments** between episodes; rolls them and model
  weights back if a training step fails. Checkpoints atomically after each
  successful episode and resumes from the latest checkpoint.
- Starts from the validated Slice 5E1 weights by default, though **5E1 has no
  saved optimizer moments**, so its Adam moments are initialized anew.

This is **not yet** paper-scale 21-actively-scheduled-cell training,
full 100-MHz PHY, dynamic CSI-aging/mobility, or PF benchmarking.
There is no claim of convergence. In particular, `no_published_intercell_links`
means real intercell public feedback is *missing*, not measured zero.

## CHPC execution

On a login node, from repository branch `phase6/r-iterative-ppo-slice5e2`:

```bash
# Smoke: two fresh physical episodes, actual optimizer updates, small resources.
JOB_ID=$(sbatch --parsable --time=00:15:00 \
  --export=ALL,ORAN_EPISODES=2,ORAN_TESTS=1 \
  --output="$HOME/ORAN_PhaseVI_R_5E2_GPU_%j.log" \
  scripts/run_phase6_r_5e2_gpu.slurm)
echo "$JOB_ID" > "$HOME/ORAN_PhaseVI_R_5E2_JOB_ID.txt"

# AFTER smoke passes, continue the SAME run from its checkpoint, to 30 total:
JOB_ID=$(sbatch --parsable --time=01:30:00 \
  --export=ALL,ORAN_EPISODES=30,ORAN_TESTS=0 \
  --output="$HOME/ORAN_PhaseVI_R_5E2_GPU_%j.log" \
  scripts/run_phase6_r_5e2_gpu.slurm)
echo "$JOB_ID" > "$HOME/ORAN_PhaseVI_R_5E2_JOB_ID.txt"

# Inspect:
JOB_ID=$(cat "$HOME/ORAN_PhaseVI_R_5E2_JOB_ID.txt")
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
cat "$HOME/ORAN_PhaseVI_R_5E2_GPU_${JOB_ID}.log"
```

Checkpoints and metrics are in `~/ORAN_PhaseVI_R_5E2_campaign/`:
`latest.pt` and `metrics.jsonl`. `--episodes` is **total episodes**, not an
additional count. An exclusive file lock prevents simultaneous writers.

Do not submit the long training job before checking the 2-episode smoke.
