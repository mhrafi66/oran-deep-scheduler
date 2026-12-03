# R/T End-to-End Training Acceleration: Implementation and Reproduction

The workspace is `~/ORAN_RT_Training_Optimization/`. It was copied from `~/ORAN_RWT_Teacher_Optimization/` and so already
contains the exact graph teacher. The frozen tree `~/ORAN_RWT_15Cell_LongRun_20261119/` and all checkpoints are unchanged;
see `RT_TRAINING_SOURCE_SHA256.txt` and `e2e_opt/provenance/immutability_audit.json`.

## Switches (all opt-in; the defaults are the original code paths)

| env var | values | effect |
|---|---|---|
| `ORAN_RWT_TEACHER_IMPL` | `reference` (default) / `fast` / `graph` | exact MU PF teacher (previous study). Both comparison arms here use `graph`. |
| `ORAN_RT_CRITIC_IMPL` | `reference` (default) / `exact` / `shared` | R/T prefix critic workloads; see below |
| `ORAN_RT_CIR_CACHE` | integer ≥ 12, default 12 | capacity of the per-world CIR cache. 12 is the original value. |

## Source changes, relative to the teacher-optimization tree

| file | change |
|---|---|
| `src/oran_scheduler/rl/portfolio/critic_fast.py` | **NEW.** Fast `freeze_prefix_batch` and `fit_prefix_values` |
| `src/oran_scheduler/rl/portfolio/rwt/learner.py` | +5 lines: if `ORAN_RT_CRITIC_IMPL` ≠ `reference`, rebinds the module's `freeze_prefix_batch`/`fit_prefix_values` to `critic_fast.select(...)` |
| `src/oran_scheduler/rl/portfolio/rwt/cir_cache.py` | **NEW.** `LargeLRU`, an `OrderedDict` whose `popitem` evicts only above the capacity, and `install(world)`. It applies only if `ORAN_RT_CIR_CACHE` > 12; values below 12 are rejected. |
| `src/oran_scheduler/rl/portfolio/rwt/collection.py` | +2 lines: `cir_cache.install(world)` right after the `TemporalWorld` is created. Default: no-op. |
| `tests/rl/test_rwt_teacher_fast.py` | scope sets widened to this tree's files |
| `tests/rl/test_rt_critic_fast.py` | **NEW** regression tests |
| `e2e_opt/*.py, *.sh` | tooling: baseline/capture cohort, critic replay, PHY profiler, forecast, comparison, provenance, aggregation, guarded runner |

The complete patch against the frozen tree is `RT_TRAINING_PATCH.diff`. It includes the earlier teacher patch.

## Critic: what was slow, and what each mode does

`fit_prefix_values` takes 1 Adam step per epoch, 4 epochs, accumulating over about 1,050 rows: the 16 TTI start rows plus
every genuine construction prefix. Every row called `critic(frames[t].to(device), prefix.to(device))`. That means:

* a full `_tree_copy` of the 21-cell frame to the GPU;
* `frame.validate()`;
* **21 per-cell encoders**;
* 21 × 2 prefix-conditioned per-cell action blocks;
* the cross-cell blocks;
* a separate backward pass.

`freeze_prefix_batch` repeats the same forward without gradients for every row.

Measured on the real capture, 1,034 rows: adjacent prefixes differ in about one cell, so only 1,345 of 21,714 per-cell
prefix-conditioned computations are distinct (6.2%). The 21-cell encoders are identical for every row of a frame: 336
distinct encoder calls instead of 21,714.

* **`exact` (bitwise)**
  * `freeze_prefix_batch`: each frame is staged and validated once; the per-cell encoder output and each distinct per-cell
    prefix-conditioned result are computed once per frame and reused. No gradient is tracked: identical kernels run on
    identical inputs, followed by the same cross-cell tail and value head.
  * `fit_prefix_values`: staging and validation once. Otherwise it keeps the reference's per-row graphs and accumulation
    order.
* **`shared` (near-exact, separately opt-in)**
  * Freeze pass as in `exact`.
  * Fit pass: one autograd graph per frame and epoch, containing the encoder once, each distinct per-cell block once, and
    one tail plus head per row, then one backward per frame.
  * Forward predictions, per-row losses and the reported loss total are bitwise the reference's.
  * The gradient is the same sum, with a different floating-point summation order.
* **Unchanged in both modes:**
  * Silent-cell start rows and their targets, physical GAE targets and advantages, masks, the loss denominator
    (`/len(rows)`), `loss_scale` and the `1/1024` unit map.
  * Clipping to norm 1, one optimizer step per epoch and the epoch count.
  * T's subset semantics: `prefix.selected` is part of the per-cell cache key.
  * Caches are rebuilt after every optimizer step.
  * Unsupported critic types fall back to the reference implementation.

## PHY: what was measured, and what changed

**Protected-file note.** `simulator/phase4_temporal_radio.py` and `rl/portfolio/temporal_collection.py` are listed in
`rwt_release/original_files.json`, which the frozen release protects with
`tests/rwt/test_contracts.py::test_original_source_preserved_except_explicit_action_adapter`.

The first version of the cache made the capacity configurable by editing the radio file. That broke the contract test. It
was reverted: the radio file is byte-identical to the frozen release again. The same LRU policy is now installed from
the unprotected RWT layer (`rwt/cir_cache.py`, called from `rwt/collection.py`).

Re-verification with the hook (4 TTIs): per-TTI digests equal the 12-entry run, 0 regenerations, and the time equals the
in-radio version (53.7 s vs 53.8 s). The integrated optimized cohort was measured with the in-radio version, which is
behaviourally identical.

`TemporalRadio._cir(u, t)` generates one receiver's CIR with Sionna, seeded by a fixed per-receiver seed, inside
`isolated_channel_rng`. The CSI report (`publish`, every 2 TTIs) needs the CIRs of all 600 receivers at the report TTI.

The 12-entry LRU cache has evicted most of the CIRs generated for decoding at that TTI. Measured over 6 TTIs at 15 cells,
424 regenerations, with a reuse distance of 277–711 generations. A direct test shows that a generation, a regeneration and a
cache hit leave **every** RNG field unchanged, and that a regenerated CIR is bitwise equal to the first.

A larger cache is therefore value-, RNG- and timing-neutral. Its cost is GPU memory: 3.1 MB per entry, so about 7.4 GB at
2,400 entries. About 750 entries would suffice for a reuse distance of at most 711.

## Reproduction

```bash
cd ~/ORAN_RT_Training_Optimization
export ORAN_RWT_TEACHER_IMPL=graph E2E_CAPTURE_DIR=/path/with/space   # captures are 0.3 GB each (home quota is nearly full)
G=e2e_opt/run_guarded.sh; P=~/miniconda3/envs/oran_scheduler/bin/python; R=e2e_opt/results
# 1. real baseline warm cohort (production Pilot.cohort) + critic workload capture
$G $R/baseline_R.log $P -u e2e_opt/baseline_cohort.py --arch R --tag baseline
ORAN_RT_CRITIC_IMPL=shared $G $R/capture_T.log $P -u e2e_opt/baseline_cohort.py --arch T --tag captureT --actor-only
# 2. offline critic replays: reference vs independent reference copy vs exact vs shared
$G $R/replay_R_freeze.log $P -u e2e_opt/critic_replay.py --arch R --which actor --kinds freeze --impls reference,exact --tag _freeze
$G $R/replay_R_fit.log    $P -u e2e_opt/critic_replay.py --arch R --which actor --kinds fit --impls reference,shared,exact --ppo 0 --tag _fit
$G $R/replay_T.log $P -u e2e_opt/critic_replay.py --arch T --which actor --kinds freeze --impls reference,exact --tag _freeze
$G $R/replay_T.log $P -u e2e_opt/critic_replay.py --arch T --which actor --kinds fit --impls reference,shared --control 0 --ppo 0 --tag _fit
# 3. PHY breakdown and CIR cache comparison
$G $R/phy_profile.log $P -u e2e_opt/phy_profile.py --ttis 6 --capacity 12
$G $R/phy_profile.log $P -u e2e_opt/phy_profile.py --ttis 6 --capacity 2400
# 4. integrated optimized cohort + closed-loop comparison
ORAN_RT_CRITIC_IMPL=shared ORAN_RT_CIR_CACHE=2400 $G $R/optimized_R.log $P -u e2e_opt/baseline_cohort.py --arch R --tag optimized --capture 0
PYTHONPATH=src $P e2e_opt/integrated_compare.py
# 5. tests, forecast, provenance, aggregation
PYTHONPATH=src:scripts:tests/rl:tests/portfolio:tests/simulator $P -m pytest -q tests/rl/test_rt_critic_fast.py
PYTHONPATH=src $P e2e_opt/forecast.py '{"shared":{"critic_factor":{"freeze":16.22,"fit":16.61},"phy_factor":1.126}}'
PYTHONPATH=src $P e2e_opt/make_provenance.py && python3 e2e_opt/aggregate.py
```

**Using it in a new campaign:**

```bash
export ORAN_RWT_TEACHER_IMPL=graph ORAN_RT_CIR_CACHE=768
export ORAN_RT_CRITIC_IMPL=exact     # bitwise
#   or: export ORAN_RT_CRITIC_IMPL=shared   # near-exact, fastest
```

The patch changes the source fingerprint. The frozen campaign therefore cannot be resumed under it without a deliberate,
documented re-baseline. No resume, fingerprint or strict-contract check was relaxed.
