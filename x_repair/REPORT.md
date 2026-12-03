# Architecture X — performance and scientific acceptance report (CPU)

**Scope.** All results here were measured on CPU. None is CUDA evidence, and no CHPC job was submitted.

**Protocol.** Canonical temporal X protocol, as in the earlier six-seed benchmark: two controlled cells in the 21-cell
frame, 12 UEs, 18 RBGs, 16 physical TTIs per scenario, 128-byte original packets, cold-start prices 0.1.

**Arms.** Every arm is evaluated on identical offered packets within each seed:
- **Initial:** the canonical CPU initial actor.
- **Repaired:** the evidence-gated learner, source a5fb4e9c…, 6 training cohorts, so one gate decision.
- **Reference b0:** the 2a89 source with its native behavior seed, 4 cohorts. This exactly reproduces the earlier
  canonical "zero-head ÷1024 candidate".
- **Reference b1:** the same source, configuration and initial actor, with only the behavior-sampling seed changed.
- **SU-PF:** the unchanged simulator's reported-CSI SU-PF.

MU-PF is not available on this simulator path and was not evaluated.

**Seeds.** Pilot 22490017 22491026 22492035 22493044. Historical fresh 23590019 23591028. Confirmation 24690017 24691026,
declared before the repair decision (TRACKER.md).

## Result

**Scientific acceptance: FAIL: scientific criteria** (exit 3). Evidence is complete and bound: C1–C3 pass. The repaired policy serves on every seed (C4), is not worse than the reference trained policy (C6: +6.98 / +9.33 / +9.26 pp on pilot / fresh / confirmation), keeps sampled delivery (C7) and resumes exactly (C8). It shows no learning gain over the initial actor (C5: +0.00 pp on every split), because no update was supported by the evidence.

The native learner trained twice with different behavior seeds lands at 24.85% and 33.35% pilot greedy delivery, against 31.83% initially. On confirmation it lands at 26.85% and 27.63%, against 36.10% initially. The earlier −10.5 pp candidate result is one draw from this spread.

## Per-seed results (timely original packets / UE–RBG assignments)

| Seed | Split | Offered packets | Initial greedy | Repaired greedy | Reference b0 greedy | Reference b1 greedy | SU-PF |
|---|---|---|---|---|---|---|---|
| 22490017 | pilot | 82 | 24 / 1530 | 24 / 1530 | 18 / 1450 | 27 / 1444 | 5 / 432 |
| 22491026 | pilot | 57 | 18 / 1213 | 18 / 1213 | 13 / 1031 | 17 / 1121 | 3 / 351 |
| 22492035 | pilot | 72 | 21 / 1333 | 21 / 1333 | 20 / 1257 | 24 / 1237 | 13 / 369 |
| 22493044 | pilot | 67 | 25 / 1404 | 25 / 1404 | 18 / 1307 | 25 / 1233 | 9 / 396 |
| 23590019 | fresh | 68 | 27 / 1404 | 27 / 1404 | 21 / 1324 | 24 / 1201 | 10 / 432 |
| 23591028 | fresh | 61 | 24 / 1239 | 24 / 1239 | 18 / 1172 | 22 / 1148 | 9 / 378 |
| 24690017 | confirmation | 66 | 26 / 1386 | 26 / 1386 | 21 / 1326 | 21 / 1333 | 12 / 378 |
| 24691026 | confirmation | 64 | 21 / 1404 | 21 / 1404 | 14 / 1302 | 15 / 1328 | 9 / 378 |

| Seed | Initial sampled | Repaired sampled | Reference b0 sampled |
|---|---|---|---|
| 22490017 | 14 / 854 | 14 / 854 | 15 / 840 |
| 22491026 | 12 / 703 | 12 / 703 | 12 / 703 |
| 22492035 | 17 / 772 | 17 / 772 | 17 / 767 |
| 22493044 | 16 / 825 | 16 / 825 | 16 / 825 |
| 23590019 | 15 / 712 | 15 / 712 | 15 / 713 |
| 23591028 | 18 / 783 | 18 / 783 | 18 / 783 |
| 24690017 | 17 / 868 | 17 / 868 | 17 / 864 |
| 24691026 | 11 / 844 | 11 / 844 | 11 / 841 |

| Split | Mode | Initial | Repaired | Reference b0 | Reference b1 | SU-PF |
|---|---|---|---|---|---|---|
| pilot | greedy | 31.83% | 31.83% | 24.85% | 33.35% | 10.71% |
| pilot | sampled | 21.40% | 21.40% | 21.71% | — | 10.71% |
| fresh | greedy | 39.53% | 39.53% | 30.20% | 35.68% | 14.73% |
| fresh | sampled | 25.78% | 25.78% | 25.78% | — | 14.73% |
| confirmation | greedy | 36.10% | 36.10% | 26.85% | 27.63% | 16.12% |
| confirmation | sampled | 21.47% | 21.47% | 21.47% | — | 16.12% |

| Seed | Model | goal genuine / STOP | bundles / SKIP / bands | residual genuine / STOP / additions | ACK / NACK |
|---|---|---|---|---|---|
| 22490017 | initial | 14 / 14 | 0 / 0 / 0 | 1026 / 0 / 1026 | 21 / 64 |
| 22490017 | repaired | 14 / 14 | 0 / 0 / 0 | 1026 / 0 / 1026 | 21 / 64 |
| 22490017 | reference_b0 | 28 / 6 | 22 / 9 / 123 | 921 / 0 / 921 | 21 / 66 |
| 22490017 | reference_b1 | 14 / 14 | 0 / 0 / 0 | 1026 / 0 / 1026 | 23 / 65 |
| 22491026 | initial | 11 / 11 | 0 / 0 / 0 | 810 / 11 / 799 | 18 / 50 |
| 22491026 | repaired | 11 / 11 | 0 / 0 / 0 | 810 / 11 / 799 | 18 / 50 |
| 22491026 | reference_b0 | 20 / 4 | 16 / 2 / 124 | 612 / 38 / 574 | 18 / 49 |
| 22491026 | reference_b1 | 18 / 11 | 7 / 7 / 0 | 780 / 2 / 778 | 20 / 55 |
| 22492035 | initial | 14 / 13 | 1 / 1 / 0 | 939 / 17 / 922 | 20 / 55 |
| 22492035 | repaired | 14 / 13 | 1 / 1 / 0 | 939 / 17 / 922 | 20 / 55 |
| 22492035 | reference_b0 | 24 / 5 | 19 / 2 / 127 | 857 / 41 / 816 | 23 / 56 |
| 22492035 | reference_b1 | 19 / 13 | 6 / 6 / 0 | 936 / 0 / 936 | 25 / 57 |
| 22493044 | initial | 12 / 12 | 0 / 0 / 0 | 918 / 18 / 900 | 24 / 54 |
| 22493044 | repaired | 12 / 12 | 0 / 0 / 0 | 918 / 18 / 900 | 24 / 54 |
| 22493044 | reference_b0 | 22 / 5 | 17 / 2 / 125 | 757 / 25 / 732 | 23 / 59 |
| 22493044 | reference_b1 | 21 / 14 | 7 / 7 / 0 | 867 / 0 / 867 | 26 / 58 |
| 23590019 | initial | 12 / 12 | 0 / 0 / 0 | 954 / 0 / 954 | 25 / 53 |
| 23590019 | repaired | 12 / 12 | 0 / 0 / 0 | 954 / 0 / 954 | 25 / 53 |
| 23590019 | reference_b0 | 24 / 5 | 19 / 6 / 123 | 813 / 0 / 813 | 25 / 55 |
| 23590019 | reference_b1 | 23 / 13 | 10 / 10 / 0 | 894 / 0 / 894 | 25 / 61 |
| 23591028 | initial | 11 / 11 | 0 / 0 / 0 | 864 / 21 / 843 | 21 / 48 |
| 23591028 | repaired | 11 / 11 | 0 / 0 / 0 | 864 / 21 / 843 | 21 / 48 |
| 23591028 | reference_b0 | 24 / 6 | 18 / 3 / 125 | 757 / 38 / 719 | 23 / 50 |
| 23591028 | reference_b1 | 13 / 13 | 0 / 0 / 0 | 810 / 0 / 810 | 25 / 45 |
| 24690017 | initial | 10 / 10 | 0 / 0 / 0 | 900 / 0 / 900 | 25 / 52 |
| 24690017 | repaired | 10 / 10 | 0 / 0 / 0 | 900 / 0 / 900 | 25 / 52 |
| 24690017 | reference_b0 | 22 / 4 | 18 / 5 / 123 | 723 / 3 / 720 | 25 / 57 |
| 24690017 | reference_b1 | 12 / 12 | 0 / 0 / 0 | 918 / 0 / 918 | 23 / 59 |
| 24691026 | initial | 14 / 13 | 1 / 1 / 0 | 918 / 0 / 918 | 21 / 57 |
| 24691026 | repaired | 14 / 13 | 1 / 1 / 0 | 918 / 0 / 918 | 21 / 57 |
| 24691026 | reference_b0 | 25 / 5 | 20 / 4 / 126 | 754 / 10 / 744 | 20 / 61 |
| 24691026 | reference_b1 | 20 / 14 | 6 / 6 / 0 | 890 / 5 / 885 | 19 / 69 |

Split percentages are arithmetic means of per-seed timely-byte fractions.

**Repaired equals initial.** The repaired arm is identical to the initial actor because its single gate decision
withheld the update (p = 1.0). Its rows reproduce the initial rows exactly, which is a determinism check rather than a
second measurement.

**Reference dispersion.** Reference b0 and b1 share source, configuration, initial actor and worlds; only the behavior
samples differ. Their difference is the training noise that the earlier single-run comparisons could not separate from
the critic change.

## Scientific acceptance (`scripts/scientific_phase4_x.py`, thresholds in `ACCEPTANCE_CPU.json`)

| Check | Result |
|---|---|
| C1_complete_matrix | pass |
| C2_bindings | pass |
| C3_packet_identity | pass |
| C4_trained_greedy_service_every_seed | pass |
| C5_learning_gain | FAIL |
| C6_no_loss_vs_reference | pass |
| C7_sampled_not_degraded | pass |
| C8_exact_resume | pass |

| Split | candidate − initial, greedy (pp) | candidate − reference, greedy (pp) | candidate − initial, sampled (pp) | reference − initial, greedy (pp) |
|---|---|---|---|---|
| pilot | +0.00 | +6.98 | +0.00 | -6.98 |
| fresh | +0.00 | +9.33 | +0.00 | -9.33 |
| confirmation | +0.00 | +9.26 | +0.00 | -9.26 |

Thresholds: max_sampled_loss_pp=2.0, min_gain_vs_reference_pp=0.0, min_learning_gain_pp=0.0, min_trained_greedy_assignments=1, min_trained_greedy_timely_bytes=1, physical_ttis=16.

## What this establishes and what it does not

- **What is established:**
  - Trained greedy outcomes at this scale are dominated by training noise.
  - The repaired learner does not move the actor on noise, and therefore keeps the initial actor's greedy service on
    every seed.
  - The acceptance gate fails closed on zero service, on missing or mismatched evidence and on absent learning gains.
- **What is not established:** that X learns to improve timely delivery. At this scale no update direction was
  distinguishable from noise, so none was applied, and C5 fails by construction.
- **Next test:** the bounded GPU acceptance (`chpc_x/README_CHPC_X.md`). It runs 18 cohorts × 3 behavior replicates
  per arm and records whether the gate ever opens and whether opened updates improve delivery.
