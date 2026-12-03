# Architecture X — repair learning, not just STOP collapse (2026-11-22/23)

Starting point: a5fb4e9c…1b86 (`ORAN_X_Evidence_Gated_Repair.zip`), re-verified. This source has the fingerprint in
`../SOURCE_SHA256`. The previous repair's files are kept in `../x_repair/`, unchanged.

Every result here is a CPU run at reduced scale (2 active cells, 12 UEs, 18 RBGs, 16 TTIs). None of it is CUDA evidence
or full-scale 21-cell/273-PRB evidence. No Slurm job was submitted.

| File | Content |
|---|---|
| ROOT_CAUSE.md | causal chain from packet outcomes to STOP margins; matched counterfactuals; credit rules; closed-loop test |
| REPORT.md | ablations A–D (3 replicates × 18 cohorts), matched evaluation, CPU acceptance, verdict |
| CHANGELOG.md, source.diff | every source change, explained; full diff against a5fb |
| EXPERIMENTS.json | E6–E10 machine-readable results |
| ACCEPTANCE_CPU.json | v2 acceptance, predeclared candidate D vs native A: FAIL (scientific) |
| ACCEPTANCE_CPU_C_exploratory.json | same criteria with C as candidate (not predeclared): FAIL, classification "inconsistent" |
| TRACKER.md | timeline, decisions, predeclarations (including the GPU run's) |
| CONTINUE_PROMPT.md | handoff for the next session |
| evidence/, tools/ | raw outputs; the scripts that produced them (scratch harness; the PHY is untouched) |
| ../chpc_x/README_CHPC_X.md | confirmatory one-GPU acceptance and the job-16852770 history commands |

## Verdict

- **Proven learning: no.** The predeclared candidate D fails acceptance in every replicate (greedy gain ≤ 0 on the
  fresh split).
- **Learning signal: yes, for the stochastic policy (exploratory).** Credit from each cell's first-ACK outcome, used with
  native PPO every cohort (C), raises sampled timely delivery in 3/3 replicates on 3/3 splits (+1.5 to +4.6 pp) and
  greedy delivery on pilot and confirmation in 3/3. The same schedule with the native advantage (A) does not learn and
  collapses in 2/3 replicates.
- **Greedy improvement: inconclusive.** It fails the all-splits rule on the historical fresh split (−1.47 pp in 2/3).
- **Next step: the bounded confirmatory GPU run, predeclared before any GPU run.** Candidate C, reference A, ablations B
  and D, 3 replicates × 18 cohorts, the predeclared splits plus 4 never-used seeds. Prepared, not submitted.
