# R/W/T Training Impact of the Exact Teacher Acceleration (ESTIMATE)

> **This is an estimate, not a measured training run.** No training campaign was run, as the assignment required. The
> estimate combines two sources:
>
> * **(a) The earlier audit's per-cohort profile.** Source: `~/ORAN_Training_Bottleneck_Audit_20261123/TRAINING_BOTTLENECK_ROOT_CAUSE.md`,
>   §1. It gives the measured teacher-label seconds per cohort.
> * **(b) The speedups measured in this study.** Source: `RWT_TEACHER_BENCHMARK_RESULTS.csv`. These cover a full 16-TTI
>   teacher episode at the 15-cell × 40-UE training geometry, on the same node (RTX 6000 Ada), with exclusive GPU.

## Inputs

| | R | W | T |
|---|---:|---:|---:|
| Profiled cohort wall time (audit) | 56.1 min = 3,366 s | 48.6 min = 2,916 s | 43.9 min = 2,634 s |
| Teacher label generation per cohort (audit) | 984 s | 965 s | 714 s |
| MU evaluations per 16-TTI teacher episode (measured here) | 42,753 | 42,753 | 42,753 |
| Audit count | 41.7k–43.4k per episode, about 170k per cohort | same | same |
| Reference latency (measured here, p50 per evaluation) | 4.19 ms | 4.16 ms | 4.14 ms |
| Audit latency in training | 4.2–5.9 ms | same | same |
| Measured episode speedup, exact eager | 3.77× | 3.76× | 3.77× |
| Measured episode speedup, exact CUDA graph | 12.77× | 12.48× | 12.64× |

The per-episode evaluation count measured here falls inside the audit's per-episode range. The reference per-evaluation
latency matches the low end of the audit's training latencies. So the measured speedup ratio carries over to training.

## Estimated per-cohort effect

The estimate is: saved = teacher seconds × (1 − 1/speedup).

| | R | W | T |
|---|---:|---:|---:|
| **graph:** teacher seconds | 984 → 77 | 965 → 77 | 714 → 56 |
| **graph:** cohort saving | **≈ 907 s (27%)** | **≈ 888 s (30%)** | **≈ 658 s (25%)** |
| **graph:** estimated cohort time | ≈ 41.0 min (1.37×) | ≈ 33.8 min (1.44×) | ≈ 32.9 min (1.33×) |
| **eager:** teacher seconds | 984 → 261 | 965 → 257 | 714 → 189 |
| **eager:** cohort saving | ≈ 723 s (21%) | ≈ 708 s (24%) | ≈ 525 s (20%) |
| **eager:** estimated cohort time | ≈ 44.0 min (1.27×) | ≈ 36.8 min (1.32×) | ≈ 35.1 min (1.25×) |

**One-time costs**

* The first graph-mode teacher call captures CUDA graphs. That call takes 0.90–0.92 s instead of 0.86–0.87 s at steady
  state, so capture adds about 0.04 s, once per process.
* A typical training geometry needs 17 graph shapes.
* The graph memory pool adds about 255 MiB of GPU memory: peak above base is 320 MiB for graph versus 65 MiB for the
  reference.

## What does not change

Learning behaviour is unchanged. This was verified bitwise, not estimated:

* **Collection outputs:** metrics, the allocation hash, trajectories, frames and post-collection RNG.
* **Imitation update:** loss and gradient-norm rows.
* **Actor parameters and Adam optimizer state** after the update. These are identical between the reference and fast teachers
  for R, W and T, in both eager and graph modes. A reference-vs-reference control is also identical. See
  `RWT_TEACHER_PARITY_RESULTS.json` → `training_compatibility`.

The number of teacher evaluations and every teacher label are identical. Seeds, rewards, Sionna and channel RNG streams are
untouched.

## Caveats

* The cohort-level figures assume the remaining stages keep their audited cost and do not overlap the teacher. The teacher
  runs serially inside collection, so that assumption holds.
* The patch changes the source fingerprint (see `RWT_TEACHER_IMPLEMENTATION.md`). The frozen campaign cannot be resumed
  under the patched tree without a deliberate re-baseline. The gain applies to new campaigns that set
  `ORAN_RWT_TEACHER_IMPL=graph`.
* Speedups were measured on one node type (RTX 6000 Ada, CHPC). On a different GPU or CPU the ratio may differ, because the
  reference is bound by CPU kernel launches. CPU time ≈ wall time for all three paths.

## Remaining bottlenecks after this change (from the audit, per cohort)

| | R | W | T |
|---|---|---|---|
| Sionna PHY | 840 s teacher episodes + ~224 s main | 874 + ~227 s | 675 + ~178 s |
| Critic / prefix fitting | prefix critic fit **994 s** + targets 97 s | — | prefix critic fit **731 s** + targets 71 s |
| Actor optimisation | imitation 109 s + PPO 36 s | imitation **371 s** + V-MPO **267 s** | imitation 147 s + PPO 34 s |
| Teacher labels after graph | ≈ 77 s | ≈ 77 s | ≈ 56 s |

After this change, the teacher labels are a minor share of each cohort. For R and T the largest items are the prefix critic
fit and Sionna. For W they are Sionna and imitation plus V-MPO.
