# R/W/T MU PF Teacher Generation: Optimization Report

**Result.** On the 15-cell × 40-UE training geometry, the exact CUDA-graph teacher is **12.5–12.8× faster** than the original,
and the exact eager teacher is **3.8× faster**. The measurement covers a full 16-TTI teacher episode, run on the same GPU
with exclusive access, for R, W and T separately. Teacher decisions, serialized labels, every MU rate prediction (float32 bits)
and every downstream training update are **bit-for-bit identical** to the original.

Node: CHPC `notch447`, RTX 6000 Ada (driver 580.178.04), PyTorch 2.13.0+cu126, Sionna 2.0.1. Deterministic settings were
on: `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Other documents:

* Root cause: `RWT_TEACHER_ROOT_CAUSE.md`
* Implementation: `RWT_TEACHER_IMPLEMENTATION.md`
* Cohort estimate: `RWT_TRAINING_IMPACT.md`

## 1. Runtime (15 active cells × 40 UEs, 16-TTI teacher-forced episode, seed 73400001)

Each implementation ran on the **same world state** at every TTI. Repetitions: original ×2, eager ×3, graph ×3. A TTI's
time is the median of its repetitions, and an episode's time is the sum over TTIs. Graph capture is included in the
first-call row. Sionna stepping is outside all timers.

| Arch | MU evaluations | Original | Exact eager | Exact graph | Eager speedup | **Graph speedup** |
|---|---:|---:|---:|---:|---:|---:|
| R | 42,753 | 179.8 s | 47.7 s | 14.1 s | 3.77× | **12.77×** |
| W | 42,753 | 178.3 s | 47.4 s | 14.3 s | 3.76× | **12.48×** |
| T | 42,753 | 177.6 s | 47.1 s | 14.1 s | 3.77× | **12.64×** |

**Per-MU-evaluation latency.** Computed per TTI, over the TTIs that had MU evaluations, with all repetitions; the graph
capture call is excluded.

| Arch | Original p50 / p95 / p99 | Eager p50 / p95 / p99 | Graph p50 / p95 / p99 |
|---|---|---|---|
| R | 4.19 / 4.30 / 4.32 ms | 1.12 / 1.37 / 1.37 ms | 0.330 / 0.414 / 0.422 ms |
| W | 4.16 / 4.24 / 4.25 ms | 1.12 / 1.35 / 1.35 ms | 0.334 / 0.439 / 0.454 ms |
| T | 4.14 / 4.25 / 4.25 ms | 1.11 / 1.34 / 1.35 ms | 0.329 / 0.412 / 0.418 ms |

The three architectures share the teacher, and their speedups agree within 2.3%. No architecture regressed.

**MU prediction count.** One 16-TTI teacher episode makes 42,753 MU evaluations. The audit reported 41.7k–43.4k per
episode, about 170k per cohort. Evaluation counts are **identical** between the original and both fast paths, because the
SDS algorithm is unchanged and no candidates are pruned.

**Setup and cache costs**

* World initialization: about 4.0 s. This is identical for all paths and excluded.
* The first graph-mode call captures CUDA graphs: 0.90–0.92 s, versus 0.86–0.87 s at steady state for the same TTI. Capture
  therefore costs about 0.04 s, once per process.
* A full episode needed 17 graph shapes.
* The per-TTI bank refresh (copying the report into static buffers) is inside every timed graph call.

**Memory and CPU**

* Peak GPU memory above base: original 65 MiB, eager 65 MiB, graph 320 MiB (the CUDA-graph memory pool).
* Host process RSS during the timing benchmarks: 1.9–2.0 GB.
* CPU time ≈ wall time for all three paths (ratio 0.99–1.00). The teacher is bound by a single host thread issuing kernels.
  The speedup comes from issuing far fewer kernels and syncs, not from moving work onto more cores.

## 2. Launch and synchronisation counts per MU evaluation

These come from `torch.profiler`, on one 3-cell TTI with 540 evaluations, per architecture (`results/benchmark_*_c3.json`).
The 15-cell profiler pass was dropped after it exceeded host memory; see §6. The counts are per evaluation, so they don't
depend on cell count. They include the per-cell fixed costs amortised over only 540 evaluations.

| per evaluation | Original | Exact eager | Exact graph |
|---|---:|---:|---:|
| `cudaLaunchKernel` | 433 | 165 | 7.5 (+1 `cudaGraphLaunch`) |
| stream / event synchronisations | 94 | 6.3 | 2.3 |
| `cudaMemcpyAsync` | 107 | 8.9 | 8.6 |
| `aten::item` | 44 | 3.1 | 2.1 |
| `aten::nonzero` | 40 | 0.1 | 0.1 |

On a larger TTI (3-cell TTI 2, with 1,872 evaluations) the eager path measured 127 kernels and 2.9 syncs per evaluation,
because the per-cell fixed costs are amortised over more evaluations.

## 3. Numerical and decision parity (accepted exact paths: eager and graph)

Source: `RWT_TEACHER_PARITY_RESULTS.json`.

* **Comparison method.** Every MU score call is traced by an in-memory wrapper: band, selected candidates, float32 bits of the
  total rate and of each per-UE rate. Every SDS result is traced too: allocation tensor, bits of rate and PF sum, and
  evaluation count. Teacher labels are compared on value, dtype and device; stats are compared exactly.
* **Corpus.** 9 episodes plus an early W smoke episode, 88 TTIs in total, **53,988 score calls**. Max absolute score
  difference **0.0**. Fallbacks to the reference: **0**. Both modes are exact on every TTI.

| Episode | What it covers |
|---|---|
| R / W / T training-like | 3 cells × 10 TTIs |
| R heavy load | arrival 0.9, 512 B packets |
| T light load | arrival 0.1, deadline 12 |
| W noisy, stale CSI | 25% missing edges, −8 dB NMSE, 120 km/h |
| R small UE pool | 8 UEs |
| T fresh CSI | 16 UEs, report age 0 / period 1 |
| W HARQ-heavy | ack delay 1, deadline 3, arrival 0.95, 1500 B |

* **Coverage counted in the corpus**
  * 8,708 SDS slots, of which 7,303 had more than one candidate competing;
  * 806 slots where no candidate passed the rate gate;
  * 278 HARQ retries;
  * 22 TTIs with zero available new-data RBGs, i.e. no feasible user;
  * UE pools of 8, 16 and 40;
  * MU group sizes of 1 up to the 8 SDS slots, with up to 10 shortlisted candidates per cell.
  * **Ties:** no exact top-PF ties occurred in physical data. Tie handling is covered by
    `test_sds_selection_rules_identical_synthetic`: 60 synthetic cases with forced exact ties, on CPU and CUDA.
* **15-cell benchmark.** Labels and stats were equal to the reference on all 16 TTIs × R/W/T, for both fast paths, over
  128,259 evaluations.
* **Training-update parity.** This ran through the production `collection.collect(..., origin='teacher_demonstration_data')`
  plus `RWTLearner.imitate`, from the real checkpoints, on 2 cells × 16 TTIs. The following were all **identical** for R,
  W and T, in both graph and eager modes:
  * collection metrics (including `allocation_sha256`);
  * trajectory records (native traces, legal masks, old log-probabilities, genuine flags, forced retries, observations);
  * frames and post-collection RNG;
  * imitation loss and gradient-norm rows;
  * every actor parameter and every Adam state tensor.

  A reference-vs-reference control is also identical.

## 4. Tests

| suite | result |
|---|---|
| New `tests/rl/test_rwt_teacher_fast.py`, working tree | **11 / 11 passed** (after a path fix to the integrity test, the 2 affected tests were re-run and passed): file scope, selector, synthetic SDS on CPU and CUDA, physical bitwise for R/W/T, small pool plus HARQ, fallback on an invalid report, separate-process frozen-tree comparison, integrity |
| Existing suites, frozen tree (teacher, SDS, RWT contracts and CUDA, R phase6, portfolio, W V-MPO, T world) | **246 / 246 passed** |
| Same existing suites, working tree with the patch | **246 / 246 passed** |
| New plus existing suites on a **scratch copy of the frozen tree with the patch applied** | **257 / 257 passed**, 0 skipped (11 new + 246 existing). Fresh `rsync` of the frozen tree, `patch -p1` rc=0, `PYTHONPATH` pointing at the scratch `src` |

No test was weakened. Source-fingerprint and strict-resume checks are untouched. There are no frozen-tree failures to report.

## 5. Integrity

Source: `RWT_TEACHER_SOURCE_SHA256.txt` and `teacher_opt/provenance/immutability_audit.json`.

* **Frozen source tree.** Unchanged, verified file by file against the hashes taken at task start.
* **Checkpoints.** Unchanged: R `cohort_001`, W `cohort_012`, T `cohort_013`.
* **Inference-optimization workspaces.** All 5 (R, W, S, T, X) unchanged.
* **Patch.**
  * Contents: 1 modified file (`rwt/collection.py`), 1 new source file (`rwt/teacher_fast.py`), 1 new test, and tooling in
    `teacher_opt/`.
  * `patch -p1` on a clean copy of the frozen tree returns 0 and reproduces every working file byte for byte.
* **Source fingerprint.** It changes from `b64c7826…` to `2c0f46ea…`. This is expected and disclosed; the checks were not
  relaxed.

## 6. Unsuccessful attempts, limitations and disclosures

* **First graph implementation (use-after-free).** Graphs referenced per-predictor scalar tensors that were later freed. The
  flags read garbage, so every call fell back to the reference. Results stayed correct, but there was no speedup. Fixed by
  moving the scalars into a persistent per-device bank. Fallback rate is now 0.
* **Tracer hid flags.** In an early parity harness, the tracer hid the predictor, so the flag checks didn't run under tracing.
  Fixed, and parity was rerun with flags active.
* **First training-compatibility run reported an imitation mismatch.** The cause was a harness bug, not the teacher:
  `Optimizer.load_state_dict` keeps Adam's CPU `step` tensors aliased to the loaded dict, so run 1 advanced the shared
  in-memory payload. Fixed with a deep copy plus a reference-vs-reference control. The invalid log is kept as
  `results/train_compat_graph_ALIASED_PAYLOAD_INVALID.log`.
* **15-cell `torch.profiler` pass ran out of host memory twice.** The first run was killed at the 80 GB job limit. The second
  was stopped by me at 44 GB, on a 2,700-evaluation TTI. The profiler is only diagnostic. Kernel and sync counts were taken
  from bounded 3-cell profiles instead, and timing runs use no profiler. The logs are in `results/failed_attempts/`.
* **Not attempted, and why**
  * `torch.compile`: kernel fusion would change floating-point contraction and reduction order, so results would not stay
    bitwise equal.
  * Batched multi-candidate RZF: batched Cholesky and solve kernels are not guaranteed bitwise equal to per-matrix calls,
    so this would be a non-bitwise path. It was not built, and nothing approximate was merged.
* **Limits of bitwise determinism**
  * Parity was verified on this GPU, driver, PyTorch and Sionna stack, with deterministic algorithms on. It was not proven
    in general.
  * The graph path replaces some data-dependent branches with masked selects. That is the same arithmetic on the selected
    elements and was verified bitwise on every evaluation above, but other hardware or library versions must re-run
    `run_corpus.sh` and the tests before relying on it.
  * Any failing precondition or device flag makes the whole call rerun with the reference teacher. Correctness then
    degrades to the reference speed, never to different labels.
* **Training-compatibility geometry.** Runs used 2 cells for 16 TTIs, to keep them bounded. Full-campaign reproducibility
  was **not** claimed. No training campaign was run.
* **Usage requirements.** The fast path is opt-in (`ORAN_RWT_TEACHER_IMPL=graph|fast`), and the default remains the
  reference. Using the fast path changes the source fingerprint, so it is for new campaigns.

## 7. Remaining bottlenecks

After this change, teacher labels drop from about 984 / 965 / 714 s per cohort (R / W / T) to about 77 / 77 / 56 s
(estimate; see `RWT_TRAINING_IMPACT.md`). The dominant remaining costs per cohort, from the audit:

* **R and T:** the prefix critic fit (994 s and 731 s) and Sionna PHY (about 1,060 s and 850 s).
* **W:** Sionna PHY (about 1,100 s) and imitation plus V-MPO (371 s + 267 s).
* **Inside the remaining teacher time:** about 7.5 kernel launches plus 2.3 syncs per evaluation, because SDS slots are
  sequential. The next step would be to batch the candidates of a slot. That cannot be guaranteed bitwise, so it would need
  separate approval as a labelled non-bitwise path.
