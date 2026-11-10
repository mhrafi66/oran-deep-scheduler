# Phase IV O-RAN Research Progress — working tracker (9 November 2026)

All six frozen Phase IV designs: R prefix PPO, S sampled MPO/twin full Q, W V-MPO, X goal/bundle prefix PPO, P causal Expert Iteration, T fixed-cardinality subset + joint PPO.

| Gate | Status | Evidence / next gate |
|---|---|---|
| Phase IV architecture finalization | COMPLETE | Frozen 56-page report and illustrated handbook; no algorithm substitution |
| R causal corrected PHY | REDUCED VALIDATION | Code foundation preserved; old R bounded rescue unsuccessful |
| S/W/X/P/T native actors and corrected real PHY | PASSED REDUCED SMOKE | 9 Nov, sampled timely bytes: X256 S512 W320 P448 T448 vs reported CSI SU-PF832; 3 active cells, 18 PRBs, not production scale |
| Five neural gradient diagnostics | PASSED DIAGNOSTIC | v0.4, synthetic `-logp` one-step updates only |
| Native trajectories and causal packet reward | REDUCED VALIDATION | v0.5 collector, strict X packet/shortlist fixes |
| Full physical-time 21 x 44 return targets | CPU TESTED, GPU SMOKE PASS | v0.6 real ledger reconciliation; check actual saved JSON evidence before stronger claims |
| W physical return-driven V-MPO actor update | v0.7 CPU TESTED, GPU PENDING | One actor step, exact reference KL, **explicit zero-value baseline**; not full V-MPO |
| W 21-cell 44-component V, eta/KL duals, resume-equivalence | NOT DONE | Required before sustained W training |
| S twin full-allocation Q/MPO and replay | NOT DONE | Needed before S campaign |
| X prefix critic/PPO, T joint critic/PPO | NOT DONE | Distinct per-stage/hierarchical actor training |
| P causal belief, teacher and Expert Iteration | NOT DONE | Calibration + nonanticipation tests first |
| Full-scale scenario/cell throughput + fairness + CSI | NOT DONE | Multiple seeds; matched corrected baselines; end-to-end scheduling latency |
| Six independent Slurm jobs, checkpoint/seed isolation | NOT DONE | Independent simulator per job/GPU, no live shared world |
| **GPT-6 Astra adversarial source/code audit** | **MANDATORY HOLD** | Immediately before full-scale submission; all six full learning paths and experiments reviewed |
| **Full-scale six-job Slurm submission** | **BLOCKED** | Only after GPU acceptance, source freeze, independent Astra audit gates pass |

> These milestones are implementation claims only where backed by source and actual test output. Positive untrained throughput is a smoke control, not learning quality or comparative performance.
