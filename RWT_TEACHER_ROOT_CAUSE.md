# R/W/T MU PF Teacher Generation: Root Cause

Scope: the shared teacher-label generator `rwt/teacher.py:teacher_actions(world, arch, mu=True)`. R, W and T all call it during
`teacher_demonstration_data` collection (`rwt/collection.py`, `teacher='MU-PF'`). The frozen tree is
`~/ORAN_RWT_15Cell_LongRun_20261119`. The working copy is byte-identical except for the patch.

## 1. Where the time goes

For every active cell, `teacher_actions` does the following:

1. Builds the SU-PF seed allocation in slot 0. HARQ-reserved RBGs are set to −1.
2. Runs `schedulers/pf_greedy_sds.py:run_pf_greedy_sds`. For each of the 18 RBGs and each of up to 7 extra MU slots, it scores
   up to 10 candidate UEs. Each score is a full single-band MU-MIMO prediction made by the closure
   `score(selected, band)` (`rwt/teacher.py:78`).

Each score call does the following:

* allocates a fresh `[8,18]` allocation, a fresh rank-tensor clone, and a `dataclasses.replace(report)`;
* calls `simulator/phase4_causal_phy.py:freeze_transmitter_from_report`. That function re-validates the **entire** CSI report
  and allocation on every call:
  * `validate_cell_allocation`;
  * `candidate_ues.unique()`;
  * `isfinite(snap).all()`, `isfinite(eff).all()` and `isfinite(rank).all()` over the full 21-cell report;
  * 18 × `selected_candidates_for_rbg`, of which 17 return empty;
  * three more `isfinite(...)` / `<0` checks on W and SINR, each a blocking `bool(...)`;
* only then runs the useful physics on the single requested band: RZF precoder (Sionna `rzf_precoding_matrix`: Cholesky +
  2 triangular solves), post-precoder MRC SINR, then `log2(1+sinr)` rate;
* in the closure, computes per-UE sums with one boolean-mask reduction per selected UE (`per_layer[b.layer_ue_position==j]`,
  a `nonzero` and a sync each);
* in SDS, reads `.item()`/`bool()` on the returned rates several times per candidate.

Measured (3 active cells, R, seed 73100001, TTI 2 with 1,872 evaluations, `torch.profiler`;
[results/profile_reference_R_small.json](teacher_opt/results/profile_reference_R_small.json)):

| per evaluation | reference | exact eager rewrite |
|---|---:|---:|
| wall time | 3.7 ms | 1.06 ms |
| `cudaLaunchKernel` | 419 | 127 |
| `cudaStreamSynchronize`, i.e. device→host blocking | 99 | 2.9 |
| `cudaMemcpyAsync` | 112 | 4.4 |
| `aten::nonzero` | 41 | 0.03 |
| `aten::item` | 48 | 0.6 |
| aten ops | 1,627 | 454 |

cProfile ([results/cprofile_reference_R_small.txt](teacher_opt/results/cprofile_reference_R_small.txt), TTI 0, 540
evaluations, 2.20 s):

| Item | Time |
|---|---:|
| `freeze_transmitter_from_report`, cumulative | 1.90 s |
| `validate_cell_allocation` | 0.34 s |
| `selected_candidates_for_rbg`, 9,774 calls | 0.30 s |
| `torch.isfinite`, 3,804 calls | 0.17 s |
| RZF matrix | 0.28 s |
| SINR | 0.27 s |

**Conclusion.** About 75% of each evaluation is per-call validation, allocation of temporary objects, and host↔device
synchronisation. Very little of it is the RZF + SINR mathematics. The GPU is mostly idle. Each evaluation is a long sequence of
tiny kernels, and about 100 blocking syncs stop CPU-side launch overlap. The evaluations are inherently sequential across SDS
slots, but they are independent within a slot. The reference still synchronises after each candidate.

## 2. Why it matters for training

Teacher labels are produced on every teacher-demonstration collection, for every cohort of every architecture:

* about 10k evaluations per TTI at 15 cells × 40 UEs;
* about 170k MU predictions per cohort (measured in `RWT_TEACHER_BENCHMARK_RESULTS.csv`).

The earlier training audit attributed these teacher-label seconds per cohort:

| Architecture | Teacher-label seconds per cohort |
|---|---:|
| R | about 984 s |
| W | about 965 s |
| T | about 714 s |

These seconds are pure overhead relative to the learning update.

## 3. What is *not* the cause

* Sionna channel generation and world stepping are outside the teacher and were not touched.
* Imitation, PPO updates and actor inference are separate and covered by other audits.
* The SDS algorithm's evaluation count is fixed by the algorithm. The optimisation keeps it identical and does not prune
  candidates, because pruning would change decisions.

## 4. Fix strategy (implemented; see RWT_TEACHER_IMPLEMENTATION.md)

1. Validate the invariants **once per cell-call** instead of once per evaluation. Keep host copies of the masks, ranks and edge
   validity. Use the identical numerical op sequence for RZF, SINR and rate. Turn the per-evaluation validity checks into
   device flags, read once per SDS slot. Any flagged problem falls back to the reference implementation.
2. Score all candidates of an SDS slot before a single device→host transfer of the stacked rates and PF sums. Selection is
   applied in the reference order with the reference comparison rules.
3. Optionally capture the fixed-shape per-evaluation body (keyed by UE count, layer count and band width) as a CUDA graph.
   Static report buffers are refreshed per TTI. Each evaluation replays the graph after a pinned index copy.
