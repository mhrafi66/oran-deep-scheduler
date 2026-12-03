# Continuation prompt (paste into a new session if this work is interrupted)

You are continuing the Architecture X causal-repair work for the University of Utah O-RAN Phase IV project. Read, in
order: `x_repair/ROOT_CAUSE.md`, `x_repair/TRACKER.md`, `x_repair/EXPERIMENTS.json`, `x_repair/ACCEPTANCE_CPU.json`,
`x_repair/CHANGELOG.md`, `chpc_x/README_CHPC_X.md`.

Facts to keep:
- Authoritative original source 2a89c67b…3cee (shipped unchanged as `reference/oran-phase4-integrated-2a89.zip`).
  Repaired source a5fb4e9c…1b86. Verify both fingerprints before doing anything; never edit the reference.
- Causal finding: at the canonical reduced scale, the first-epoch PPO gradients of independent cohorts do not agree
  (mean cosine −0.14, signal power ≤ 0), so greedy STOP outcomes after training are realizations of sampling noise
  carried coherently by the shared STOP pathway. The critic variants do not change this.
- Repair: evidence-gated native PPO (`x_evidence_gate.py`, `x_update_gate` in `configs/temporal/X.json`). It prevents
  noise-driven collapse; it does not create learning signal. Learning is unproven.
- No CUDA run has been made by this work, and no CHPC job has been submitted. The user runs CHPC jobs. Do not submit any.
  Do not touch the user's R/W/T campaigns or the S D3b-R1 GPU job.
- Next step: the user runs `bash chpc_x/submit_x_gpu_acceptance.sh` (dry run first). Interpret `acceptance/ACCEPTANCE.json`,
  `replicates.json` (did the gate ever open? did reference replicates disperse or collapse?), `first_update/*/summary.json`
  (CUDA noise structure; device-matched control) and `smoke/gpu_smoke.json`. Optionally collect the job-16852770 step
  files with `chpc_x/collect_x_history.sh` and run `chpc_x/x_history_probe.py` to date the first historical crossing.
- Do not ban STOP, force allocations, change rewards or the PHY, or transplant S's learner into X.
