# Architecture R: isolated active-cell actor credit experiment

This is a controlled 3-active-cell *ablation*, not a replacement for the paper's
network-wide Lagrangian PPO objective. Only the actor's scalar advantage is
recomputed from the already-frozen physical-time GAE targets.

- Keep rewards, packet feedback, temporal GAE, PPO clipping, entropy, actor
  likelihoods, and full 21-cell critic training untouched.
- Reward-head advantages from the **3 active cells** are averaged. They are
  centered and standardized only over stages with genuine actor decisions.
  Drain stages and deterministic-only stages receive zero actor advantage.
- The three active cells still share one aggregate advantage per stage: no
  claim of per-cell/UE credit assignment.
- The normal full-network constrained objective is *not* preserved by
  excluding silent cells; this is a hypothesis-testing alternative only.
- Do **not** resume from the former competitive 30-episode checkpoint. Start
  from the original 5E2 checkpoint and use the SAME training seed 20271190,
  but a new run directory and new optimizer, for a controlled comparison.
- The existing held-out evaluator can compare this new policy with the same
  frozen 5E2 reference and SU-PF after an accepted 30-episode run.

Nothing in this bundle replaces an existing repo file.
