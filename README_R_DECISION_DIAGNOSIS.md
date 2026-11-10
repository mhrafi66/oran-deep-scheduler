# Architecture R: action sensitivity and stage-0-only physical ablation

This is a **read-only** follow-up to the accepted 2/3-cell comparison. It imports the existing `scripts/run_phase6_r_competitive_eval.py` module and calls its accepted real-Sionna coupled-PHY evaluator. Do not replace any frozen source file.

* `original_R`: first 5E1 update checkpoint.
* `trained_R`: same actor after 30 5E2 PPO episodes.
* `trained_R_SU_cap1`: same trained actor, but only its **first** UE selection on each RBG is retained, after which legal STOP actions are replayed. Existing HARQ reservations are still governed by the joint-world physical bridge and are **not** forcibly erased. This is a **post-hoc stage-0-only ablation**, not a separately trained SU policy or a paper PF-Greedy baseline. Use actual reported `mu_mimo_rbgs` to see resulting physical allocations.
* `SU_PF_reported`: existing reported-CSI, ACK-history single-user PF reference.

Causal inspection on the same real-Sionna warm-up state separately reports stage-0 logit/probability change, stage-0 action disagreement, the complete eight-stage trace disagreement, original-stage-0 STOP choices, and original log-likelihood change under the trained actor. This distinguishes checkpoint loading, small logit moves, greedy argmax invariance, and multistream performance. It does **not** prove that future results will generalize.

CPU-only tests cover the legal replay and model immutability, not physical correctness. The GPU test is the real acceptance gate. The script never runs `optimizer.step()` and hashes both model checkpoint files before/after its evaluation.

The command uses fresh output path `~/ORAN_R_Decision_Diagnosis_3cell/`, and you may resume that same path for 12 scenarios. Do not commit this one-off probe unless the GPU run passes and we decide it is a reproducible experimental artifact.
