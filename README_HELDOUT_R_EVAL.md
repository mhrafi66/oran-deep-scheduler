# Architecture R: held-out matched-seed checkpoint comparison

- Parent implementation: Architecture R 30-episode Slice 5E2 run.
- **Read-only** comparison of Slice 5E1 first-updated weights and Slice 5E2 final-30-episode weights.
- Uses the *same* existing `produce_physical_episode()` code under the two checkpoints, with unseen seed base `20270301` and matched packet offered load.
- Tests packet-original byte delivery, failure, ACK/NACK, aggregated per packet size and per scenario. Outputs `pairs.jsonl` and `summary.json` for inspection.
- This is **NOT** a PF baseline, not genuine multiuser contention, not a claim of convergence, and not full-blown generalization. Both policies still sample stochastic actions. Use it as a short holdout gate before investing in multi-cell scaling.
- The evaluation keeps the 30-episode training model/checkpoint and optimizer states unchanged, and does not execute backward/step.
- The script imports `scripts.run_phase6_r_5e2_training.produce_physical_episode`, already available on user's verified CHPC repository.

Job uses 1 GPU, 4 CPU, 32G system RAM, up to 25 min, 12 matched held-out scenario pairs by default (24 real physical episodes). An interrupted evaluation can resume without recomputing completed pairs. To increase sample size, set `ORAN_EVAL_EPISODES=24` and request longer time; previous pairs are retained. Do not run multiple evaluators against the same directory concurrently.
