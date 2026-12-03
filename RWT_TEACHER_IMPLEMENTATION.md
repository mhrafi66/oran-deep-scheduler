# R/W/T MU PF Teacher Acceleration: Implementation

## Files

| file | status | role |
|---|---|---|
| `src/oran_scheduler/rl/portfolio/rwt/teacher_fast.py` | NEW (513 lines) | exact eager teacher `teacher_actions_fast`, exact CUDA-graph teacher `teacher_actions_graph`, exact SDS `run_pf_greedy_sds` |
| `src/oran_scheduler/rl/portfolio/rwt/collection.py` | MODIFIED (+12 lines) | `select_teacher_impl(name)`; module-level `teacher_actions` chosen from env `ORAN_RWT_TEACHER_IMPL` (default `reference`) |
| `tests/rl/test_rwt_teacher_fast.py` | NEW | regression tests |
| `teacher_opt/*.py, *.sh` | NEW (tooling, outside `src`) | harness, profiling, parity corpus, benchmark, training compatibility, provenance, aggregation |

Every other file is byte-identical to the frozen tree. This is enforced by `test_only_teacher_files_changed` and by
`RWT_TEACHER_SOURCE_SHA256.txt`. Unchanged files include `rwt/teacher.py` (the reference),
`schedulers/pf_greedy_sds.py`, `simulator/phase4_causal_phy.py`, `phy/mu_mimo.py`, Sionna, the learners, rewards and
checkpoints.

## Usage

```bash
ORAN_RWT_TEACHER_IMPL=graph   # exact, fastest (CUDA only; falls back to eager on CPU worlds)
ORAN_RWT_TEACHER_IMPL=fast    # exact eager
ORAN_RWT_TEACHER_IMPL=reference  (or unset)  # original rwt/teacher.py:teacher_actions
```

`collection.teacher_actions` is bound once at import. The reference stays importable as
`rwt.teacher.teacher_actions` or `collection.select_teacher_impl('reference')`. The patch adds no new configuration key, so
checkpoint contracts and the source fingerprint semantics are unchanged.

**Fingerprint note.** `campaign_contract.source_fingerprint` hashes `src/`, `scripts/`, `configs/` and `tests/`. Applying the
patch changes it, because `collection.py` changes and `teacher_fast.py` and the test file are added:

| Tree | Fingerprint |
|---|---|
| frozen (matches `RWT_SOURCE_SHA256`) | `b64c782665b3…62875a11` |
| patched | `2c0f46eae27c…95951c41` |

`RWT_SOURCE_SHA256` and all fingerprint and resume checks were left as they were. The patched tree is therefore seen as a
different source release. It is meant for a new campaign, or for a deliberate, documented re-baseline. It is not meant for
silently resuming the frozen campaign. Resuming under the patched tree was not attempted.

## Exact eager path (`_CellPredictor`, `run_pf_greedy_sds`)

1. **Control flow is copied verbatim.** `_teacher_actions_fast` copies `teacher.teacher_actions` line for line: policy inputs,
   the shortlist with required retries, `from_phase4`, the SU seed, HARQ reservation masking, `allocation_labels`, and the T
   subset mask. The only difference is the `score` object and the SDS call.
2. **Per cell-call invariants are checked once.** Report and decision TTI, geometry, power/noise positivity, report tensor
   ranks, shapes, complex dtype and devices, sub-carrier spans, candidate identity uniqueness and range, and one combined
   finiteness check of `csi_snapshot`, `effective_channels` and `recommended_rank` are checked once. Previously these were
   checked once per evaluation. Any violation raises `_Fallback`, and the whole call is rerun by the reference, which then
   produces its own result or exception.
3. **Host copies** are made once per cell: RBG availability, eligibility, ranks and edge validity. The reference reads these
   same values from the device with one sync each.
4. **One prediction runs the reference's numerical op sequence for the requested band:**
   * build an index tensor with one H2D copy: per-layer physical UE, local layer, per-UE physical id;
   * `layer_eff = eff[0, phys, band, local]`;
   * the public DFT beam branch for missing edges, copied verbatim;
   * `sionna.phy.mimo.precoding.rzf_precoding_matrix(layer_eff, alpha=<same torch.as_tensor(alpha)>, precision='single')`;
   * snapshot gather and expansion over the band's sub-carriers;
   * the MRC SINR op sequence of `evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc`;
   * zeroing of missing layers;
   * `log2(1+sinr).mean(0).sum(0)*30000`;
   * per-UE sums over each UE's contiguous layer slice. These are the same elements in the same order as the reference's
     boolean-mask sums.

   Value-dependent validity checks are recorded as device flags instead of blocking `bool()` reads: finite W, positive
   norms and denominators, and finite non-negative SINR. The checks cover the same predicates as the reference.
5. **SDS:** `teacher_fast.run_pf_greedy_sds` keeps the reference signature and semantics:
   * `validate_pf_greedy_initial_allocation`;
   * per RBG, per slot, every eligible remaining candidate is scored. Candidate evaluations within a slot are independent
     in the reference too.
   * then a single `.tolist()` reads the stacked rates, PF sums (the `compute_pf_sum` arithmetic), the slot's current rate
     and flags;
   * the winner is chosen with the reference rules:
     * skip if `rate <= current_rate + eps`;
     * the first strictly greater PF sum wins, in candidate order;
     * stop when no candidate is accepted.

   `num_phy_evaluations`, `rbg_rate_bps` and `rbg_pf_sum` are reproduced bit for bit. Any set flag raises `_Fallback`, which
   causes a whole-call reference rerun.

## Exact CUDA-graph path (`_GraphBank`, `_GraphCellPredictor`)

* The per-evaluation body from step 4 is captured as a CUDA graph per shape key `(n_selected_ues, n_layers, band_width)`.
  A full 15-cell training-geometry episode needed 17 keys (measured), captured lazily with 2 warm-ups on a side stream and a shared memory pool.
* A **`_GraphBank`** is kept per device. It holds static copies of `csi_snapshot` / `effective_channels`, refreshed once per
  (report object, TTI). It also holds a static long index buffer, missing-edge masks, PF averages, the antenna steering
  table, persistent scalar tensors (power, noise, per-layer-count alpha), and pinned staging rows with 11 slots per SDS slot.
  The graph only references bank-owned tensors. Graphs are dropped if power or noise change.
* **Branch-free formulation.** Data-dependent Python branches in the reference become masked selects with identical
  arithmetic on the selected values. Examples: whether a layer has a missing edge (public beam vs reported channel), and the
  per-UE sums done as a `[n,2]` slice table. For the selected elements, this is the same IEEE operations on the same inputs
  in the same order. The parity results below verify this bitwise.
* **Each evaluation** stages indices into a pinned row, does one `non_blocking` H2D copy, then a graph replay, then clones
  the outputs `(per_ue, total, pf, flag)`. Flags and fallback behave as in eager mode.
* Bank refreshes use `world._teacher_fast_refreshed`, an attribute set on the world object at run time (no source change).
  The cache is invalidated by a new report object or TTI.

## Bugs found during development (fixed)

1. **Hidden predictor in tests.** The parity tracer wrapped `score` and hid `score.__self__`, so the graph staging reset and
   the flag checks were skipped under tracing. The harness now forwards `__self__`.
2. **Graph use-after-free.** Captured graphs referenced the per-cell predictor's scalar tensors, which were freed when the
   predictor was collected. The flags read garbage and every call fell back to the reference, which was correct but slow.
   The scalars now live in the per-device bank.
3. **Optimizer state aliased between runs (training-compatibility harness only).** `torch.optim.Optimizer.load_state_dict`
   keeps Adam's CPU `step` tensors aliased to the loaded dict. The first run's `opt.step()` advanced the shared in-memory
   payload, so the second run started from different step counts. The fix is to deep-copy the learner state per run, and a
   reference-vs-reference control was added. Checkpoint files were never written.

## Not done (deliberately)

* **`torch.compile` / Inductor.** Fused kernels reorder or contract floating-point ops (FMA, reduction trees), so the
  bitwise criterion would be lost. CUDA graphs replay the identical eager kernels and keep bitwise parity.
* **Batched or vectorised candidate scoring.** One batched RZF over all candidates of a slot would cut launches further. But
  batched Cholesky, triangular-solve and reduction kernels are not guaranteed bitwise equal to the per-matrix calls. Per
  the assignment, such a path would have to be labelled non-bitwise and kept unmerged. It was not implemented.
* **Cross-TTI caching** of predictions: the channels change every TTI, so caching across TTIs could not be exact.

## Reproduction

Environment: CHPC node `notch447` with an RTX 6000 Ada (driver 580.178.04), PyTorch 2.13.0+cu126, Sionna 2.0.1, conda env
`oran_scheduler`.

```bash
cd ~/ORAN_RWT_Teacher_Optimization
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 PYTHONPATH=src
PY=~/miniconda3/envs/oran_scheduler/bin/python

# 1. apply the patch to a clean copy of the frozen tree (what make_provenance.py verifies)
cp -r ~/ORAN_RWT_15Cell_LongRun_20261119 /path/to/copy && cd /path/to/copy && patch -p1 < ~/ORAN_RWT_Teacher_Optimization/RWT_TEACHER_PATCH.diff

# 2. regression tests (11 tests, about 7 min on GPU)
$PY -m pytest -p no:cacheprovider -q tests/rl/test_rwt_teacher_fast.py
./teacher_opt/run_existing_suites.sh                 # existing suites, frozen tree and working tree

# 3. parity corpus (9 episodes, reference vs eager vs graph, bitwise tracing of every score call)
./teacher_opt/run_corpus.sh
$PY teacher_opt/parity.py --arch R --cells 3 --ttis 6 --mode both   # single episode

# 4. training compatibility through production collect() + imitate()
$PY teacher_opt/train_compat.py --archs R,W,T --mode graph          # and --mode eager

# 5. benchmarks (exclusive GPU; 15-cell timing without the profiler, plus bounded 3-cell profiler counts)
./teacher_opt/run_benchmarks.sh

# 6. profiling traces, integrity audit, patch, aggregation
$PY teacher_opt/profile_reference.py --arch R --cells 3 --ttis 4 --impl reference --tag small   # and --impl optimized
python3 teacher_opt/make_provenance.py
python3 teacher_opt/aggregate.py
```

**Using it in training:** set `export ORAN_RWT_TEACHER_IMPL=graph` before starting a new campaign.
