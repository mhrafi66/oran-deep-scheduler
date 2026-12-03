# Handoff: Architecture W training acceleration (Stage 3d), status 2026-11-24 ≈23:20 MST

The full report is `W_TRAINING_OPTIMIZATION_REPORT.md`. The run directory is `w_opt/runs/run_20261124T2215/`; its
`status.log` holds the timeline.

**Recommended mode**

```bash
ORAN_W_ACTOR_IMPL=exact_fast ORAN_W_VMPO_IMPL=cached ORAN_RWT_TEACHER_IMPL=graph
```

The code is opt-in, in `src/oran_scheduler/rl/portfolio/w_train_fast.py`, with the hook in `rwt/learner.py`. Protected
originals are untouched.

**Measured on RTX 6000 Ada, all bitwise vs reference**

* Fixture: the W `cohort_012` checkpoint, labelled replay fixture.

| Workload | Reference | Optimized | Speedup |
|---|---:|---:|---:|
| A. Imitation (1 teacher episode) | 70.7 s | 16.2 s | 4.4× |
| B. Actor update (4/4 accepted) | 217.8 s | 26.0 s | 8.4× |
| Controlled rejection + rollback | 60.4 s | 13.6 s | 4.4× |
| **Production warm cohort 0 (measured, paired), learner time** | 505 s | 97 s | 5.2× |
| **Production warm cohort 0, whole cohort** | 26.2 min | 18.2 min | 1.44× |

**Fingerprints**

* W patched: `2b9e2c845df8511bca0e287319ef2437cd78138b7712c9062bc0eaa4dae43af1`
* Parent: `2c0f46ea…`
* Frozen: `b64c7826…` (unchanged)

**Tests:** working tree 279/279; patched scratch copy of the frozen tree 279/279.

**Open**

* A100 timing.
* Collection now dominates W cohorts (Sionna).
* The 30 GB replay peak memory (only a microbatched, non-bitwise option exists).
* X stays queued. The 512-cohort campaign is unsubmitted.

**Reproduce**

```bash
cd ~/ORAN_W_Training_Optimization
P=~/miniconda3/envs/oran_scheduler/bin/python
FX=<scratch fixture dir>
RUN=w_opt/runs/<tag>
w_opt/run_guarded.sh $RUN/capture.log $P -u w_opt/capture_w.py --out $FX
w_opt/run_guarded.sh $RUN/B_ref.log  $P -u w_opt/w_learner_replay.py --fixture $FX --out $RUN --tag B_ref  --stage actor_update
w_opt/run_guarded.sh $RUN/B_fast.log $P -u w_opt/w_learner_replay.py --fixture $FX --out $RUN --tag B_fast --stage actor_update --actor-impl exact_fast --vmpo-impl cached
w_opt/run_guarded.sh $RUN/A_ref.log  $P -u w_opt/w_learner_replay.py --fixture $FX --out $RUN --tag A_ref  --stage imitate
w_opt/run_guarded.sh $RUN/A_fast.log $P -u w_opt/w_learner_replay.py --fixture $FX --out $RUN --tag A_fast --stage imitate --actor-impl exact_fast
#   add --reject for the controlled rejection case
$P w_opt/compare_w.py $RUN $FX B_ref B_fast --out $RUN/compare_B.json
w_opt/run_guarded.sh $RUN/cohort_ref.log $P -u w_opt/cohort_w.py --arch W --tag reference --capture 0
ORAN_W_ACTOR_IMPL=exact_fast ORAN_W_VMPO_IMPL=cached w_opt/run_guarded.sh $RUN/cohort_fast.log $P -u w_opt/cohort_w.py --arch W --tag fast --capture 0
python3 w_opt/aggregate_w.py $RUN && PYTHONPATH=src $P w_opt/make_provenance.py
```

Notes:

* `cohort_w.py` writes into the fixed `run_20261124T2215` directory, and `w_learner_replay.py` refuses to overwrite.
  Adjust the paths for a new run.
* **Model-count convention:** simulation uses one shared W model per run from all active cells. Deployment uses seven
  local three-cell models. These measurements are centralized learner compute.
