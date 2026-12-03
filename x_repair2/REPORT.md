# Architecture X — causal ablations and scientific acceptance (CPU, reduced scale)

**Scope.**
- Every number here comes from CPU runs on the reduced canonical temporal protocol (2 active cells, 12 UEs, 18 RBGs,
  16 TTIs).
- None of it is CUDA evidence, and none of it is evidence about 21-cell / 273-PRB full-scale performance.
- No Slurm job was submitted.

**Design.**
- One initial actor (the canonical CPU initial weights) for all 12 runs.
- Training worlds are identical across arms for a given replicate (layout 20490017, cohort seeds seed + 1009k).
- Replicates b0, b1, b2 differ only in the behavior-sampling seed. Offset 0 is the native seed.
- 18 cohorts per run.
- Evaluation: every model on the 8 predeclared seeds, greedy and sampled, with identical offered packets, plus SU-PF.
  That is 216 units.
- MU-PF does not exist on this simulator path; this is declared in bindings.

| Arm | Config | Credit | Update mechanism |
|---|---|---|---|
| A | `X_native.json` | native scalar (world GAE, critic 0) | native PPO every cohort |
| B | `X_gated_pilot.json` | native scalar | evidence gate, 6-cohort block, α 0.05 (previous repair, unchanged) |
| C | `X_credit.json` | cell-immediate, baseline = mean of the previous 5 cohorts | native PPO every cohort (from cohort 1) |
| D | `X_credit_pooled.json` | cell-immediate, leave-one-out over a 6-cohort block | one pooled native PPO update per block (predeclared candidate) |

Two sanity checks:
- The new source with `X_native.json` reproduces the earlier 2a89 native replicates b0 and b1 exactly over cohorts 0–3
  (timely bytes, assignments, actor losses, critic values).
- The initial actor reproduces the earlier evaluation rows exactly (for example 22490017 greedy: 24 packets, 1530
  assignments).

## Matched results (timely-byte %, mean over split seeds; paired gain over the initial actor in parentheses)

| Model | accepted actor updates | actor ΔL2 | STOP-param ΔL2 | pilot greedy | fresh greedy | confirmation greedy | pilot sampled | fresh sampled | confirmation sampled |
|---|---|---|---|---|---|---|---|---|---|
| initial | — | — | — | 31.83 | 39.53 | 36.10 | 21.40 | 25.78 | 21.47 |
| A_b0 | 18 | 0.361 | 0.0092 | 24.53 (−7.30) | 27.25 (−12.27) | 28.41 (−7.69) | 22.06 (+0.65) | 25.87 (+0.08) | 23.04 (+1.56) |
| A_b1 | 18 | 0.330 | 0.0113 | 35.34 (+3.51) | 38.05 (−1.47) | 40.65 (+4.55) | 21.40 (+0.00) | 24.31 (−1.47) | 21.47 (+0.00) |
| A_b2 | 18 | 0.324 | 0.0114 | 16.71 (−15.12) | 19.31 (−20.21) | 18.47 (−17.64) | 21.40 (+0.00) | 25.78 (+0.00) | 21.47 (+0.00) |
| B_b0 | 1 | 0.069 | 0.0022 | 14.88 (−16.95) | 17.84 (−21.69) | 10.72 (−25.38) | 21.71 (+0.30) | 25.78 (+0.00) | 21.47 (+0.00) |
| B_b1 | 0 | 0 | 0 | 31.83 (+0.00) | 39.53 (+0.00) | 36.10 (+0.00) | 21.40 (+0.00) | 25.78 (+0.00) | 21.47 (+0.00) |
| B_b2 | 1 | 0.069 | 0.0022 | 31.39 (−0.44) | 43.45 (+3.93) | 34.56 (−1.54) | 21.40 (+0.00) | 25.78 (+0.00) | 21.47 (+0.00) |
| C_b0 | 17 | 0.387 | 0.0124 | 35.34 (+3.51) | 38.05 (−1.47) | 40.65 (+4.55) | 24.89 (+3.49) | 27.34 (+1.55) | 24.60 (+3.12) |
| C_b1 | 17 | 0.453 | 0.0159 | 35.34 (+3.51) | 38.05 (−1.47) | 39.87 (+3.76) | 25.24 (+3.84) | 29.63 (+3.85) | 26.11 (+4.64) |
| C_b2 | 17 | 0.321 | 0.0118 | 38.03 (+6.20) | 40.43 (+0.90) | 39.94 (+3.84) | 24.89 (+3.49) | 27.42 (+1.64) | 24.60 (+3.12) |
| D_b0 | 3 | 0.146 | 0.0048 | 32.23 (+0.40) | 35.76 (−3.76) | 32.24 (−3.86) | 21.71 (+0.30) | 25.78 (+0.00) | 21.47 (+0.00) |
| D_b1 | 3 | 0.153 | 0.0051 | 35.34 (+3.51) | 38.05 (−1.47) | 39.87 (+3.76) | 23.20 (+1.80) | 24.96 (−0.82) | 21.47 (+0.00) |
| D_b2 | 3 | 0.148 | 0.0048 | 34.98 (+3.15) | 34.86 (−4.66) | 36.06 (−0.05) | 21.71 (+0.30) | 25.78 (+0.00) | 21.47 (+0.00) |
| SU-PF | — | — | — | 10.71 | 14.73 | 16.12 | — | — | — |

| Arm | split | greedy gain, mean [95% t-CI, 3 replicates] | replicates ≤ 0 | sampled gain, mean [95% t-CI] | replicates ≤ 0 |
|---|---|---|---|---|---|
| A | pilot | −6.30 [−29.54, +16.93] | 2/3 | +0.22 [−0.72, +1.15] | 2/3 |
| A | fresh | −11.32 [−34.69, +12.05] | 3/3 | −0.46 [−2.63, +1.71] | 2/3 |
| A | confirmation | −6.93 [−34.53, +20.68] | 2/3 | +0.52 [−1.72, +2.76] | 2/3 |
| B | pilot | −5.80 [−29.80, +18.21] | 3/3 | +0.10 [−0.34, +0.54] | 2/3 |
| B | fresh | −5.92 [−40.19, +28.35] | 2/3 | +0.00 | 3/3 |
| B | confirmation | −8.97 [−44.32, +26.38] | 3/3 | +0.00 | 3/3 |
| **C** | pilot | **+4.41 [+0.54, +8.27]** | 0/3 | **+3.61 [+3.11, +4.10]** | 0/3 |
| **C** | fresh | −0.68 [−4.09, +2.73] | 2/3 | +2.35 [−0.88, +5.57] | 0/3 |
| **C** | confirmation | **+4.05 [+2.98, +5.12]** | 0/3 | **+3.63 [+1.46, +5.80]** | 0/3 |
| D | pilot | +2.35 [−1.87, +6.57] | 0/3 | +0.80 [−1.34, +2.94] | 0/3 |
| D | fresh | −3.30 [−7.39, +0.79] | 3/3 | −0.27 [−1.45, +0.90] | 3/3 |
| D | confirmation | −0.05 [−9.52, +9.42] | 2/3 | +0.00 | 3/3 |

Gate and block decisions (cohort: decision, sign-flip p, mean pairwise cosine of per-cohort directions):

| Run | Decisions |
|---|---|
| B_b0 | 5: withheld p=1.000 cos −0.15; **11: update p=0.031 cos +0.56**; 17: withheld p=0.375 |
| B_b1 | 5: withheld p=0.875; 11: withheld p=0.469; 17: withheld p=0.719 |
| B_b2 | 5: withheld p=0.375; **11: update p=0.031 cos +0.31**; 17: withheld p=0.062 |
| D_b0 | 5: p=0.062 cos +0.28; 11: p=0.281; 17: p=0.062 cos +0.18 (all applied; D is ungated) |
| D_b1 | 5: p=0.031 cos +0.67; 11: p=0.250; 17: p=0.031 cos +0.68 |
| D_b2 | 5: p=0.938; 11: p=0.312; 17: p=0.219 |

## What the ablation establishes (CPU, reduced scale)

1. **Credit assignment is the factor that enables learning of the stochastic policy.**
   - A and C share the update mechanism and schedule (native PPO every cohort, 17–18 accepted updates, similar parameter
     movement) and differ only in the advantage.
   - A shows no sampled gain: ≤ +0.65 pp, with 2/3 replicates at ≤ 0 on every split.
   - C improves sampled delivery in all 3 replicates on all 3 splits (+1.5 to +4.6 pp). The 95% intervals exclude 0 on
     pilot (+3.1, +4.1) and confirmation (+1.5, +5.8).
   - Over the 8 seeds, C's sampled policies deliver 137–143 timely packets against 120 for the initial actor, with the
     same assignment count (6343–6534 vs 6361) and the same ACK count (207–209 vs 205). The gain comes from which UEs are
     served when, not from more allocation or a better block-error rate.
2. **Update frequency matters at this budget.** D (same credit, 3 pooled updates in 18 cohorts) barely moves the
   sampled policy (mean ≤ +0.8 pp) and loses greedy delivery on the fresh split in all replicates.
3. **The native learner is high-variance, with collapse-like drops.** A_b2 loses 15–20 pp of greedy delivery (residual
   STOP on 389 bands, ACKs 12 vs 21 on 22490017), A_b0 7–12 pp, and A_b1 gains. This is consistent with the systematic
   STOP-ward bias of native directions (ROOT_CAUSE.md §1).
4. **The evidence gate passes biased directions.** B_b0's gate opened once on native directions (p = 0.031, cosine
   +0.56). That single pooled update cost 17–25 pp of greedy delivery on every split. B_b1 never opened and equals the
   initial actor.
5. **Greedy outcomes form a small discrete set.**
   - A_b1, C_b0, C_b1 and D_b1 produce the identical greedy matrix (pilot 35.34, fresh 38.05, confirmation 39.87–40.65).
     Their greedy policy is still "every legal UE on every band, goal STOP", but with a different construction trace;
     tiny-margin changes select one of a few deterministic configurations.
   - Greedy gains are therefore weak evidence on their own. The sampled gains, which PPO optimizes and which vary
     continuously, are what separate C from A and D.

## Scientific acceptance (scripts/scientific_phase4_x.py v2, CPU)

**Predeclared candidate D vs reference A: `FAIL: scientific criteria` (exit 3), classification "no learning".**
- Evidence checks pass: complete matrix (C1), bindings (C2), packet identity (C3), exact resume with an accepted update
  after the restore (C5), baselines declared (C6).
- Every replicate keeps greedy service and has 3 accepted updates with nonzero parameter change.
- R2 (greedy learning gain > 0 on every split) fails in all three replicates: fresh is −3.76 / −1.47 / −4.66 pp.

**C under the same per-replicate criteria (exploratory: C was not predeclared): `FAIL: scientific criteria`,
classification "inconsistent".**
- C_b2 passes R1–R5 (greedy +6.20 / +0.90 / +3.84 pp; sampled +3.49 / +1.64 / +3.12 pp).
- C_b0 fails only R2, on the fresh split (−1.47 pp: 2 packets on one of the two fresh seeds).
- C_b1 fails R2 (fresh −1.47 pp) and R3 (confirmation 39.87% vs 40.65% for the replicate-matched native A_b1).
- C passes R1 (service), R4 (sampled) and R5 (accepted updates) in all replicates.
- C5 uses C's own interrupted-run check (`evidence/ablations/resume_C/`).

**B fails ("no learning"); A is the reference.**

## Verdict

| Question | Answer |
|---|---|
| Proven learning (predeclared candidate, all replicates, every split)? | **No.** D fails. |
| Stabilization only? | **D, B:** greedy service is kept in every replicate (no zero-service collapse), but there is no consistent improvement. |
| Learning signal demonstrated? | **Yes, for the stochastic policy, exploratory.** The improved credit with the native schedule (C) raises sampled timely delivery in 3/3 replicates on 3/3 splits, and greedy delivery on pilot and confirmation in 3/3. It is not proven under the predeclared all-splits greedy rule: fresh greedy is −1.47 pp in 2/3 replicates. |
| Inconclusive? | **Greedy improvement by C is inconclusive.** Confirming it needs a predeclared run with C as candidate, more replicates or cohorts, and never-used seeds. That bounded confirmatory GPU experiment is prepared in chpc_x/. |

Machine-readable outputs:
- `ACCEPTANCE_CPU.json` (D vs A) and `ACCEPTANCE_CPU_C_exploratory.json`;
- `evidence/ablations_summary/ablations_cpu.json` (all arms, per-seed STOP, ACK and assignment statistics);
- `evidence/ablations/` (results, eval units, logs).
