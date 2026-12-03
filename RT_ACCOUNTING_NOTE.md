# R/T accounting closure (from existing logs)

**Measured cohorts**

* **46.8 → 19.7 min.** Both were **R cohort 0** (warm phase, 4 teacher episodes, cohort-0 teacher-value warm start ran),
  config `configs/rwt/fullscale/r_15cells_40ue_18prb_512cohorts.json` (seed 27111901, 15 cells × 40 UEs × 18 PRBs),
  production `Pilot.cohort` driven by `e2e_opt/baseline_cohort.py`, run on the same RTX 6000 Ada (notch447).
* **Timers.** In-memory wrappers in `baseline_cohort.py`, CUDA-synchronised. The cohort wall time excludes capture file
  I/O (5.3 s in the baseline).

**Arms**

| | Teacher | Critic | CIR cache | Start time | Wall |
|---|---|---|---|---|---:|
| Baseline | `ORAN_RWT_TEACHER_IMPL=graph` | reference | original 12 entries | 13:42:36 | 2,807 s |
| Optimized | graph | `ORAN_RT_CRITIC_IMPL=shared` | **2400 entries** | 16:19:18 | 1,179 s |

* **How the optimized cache was configured.** That run used the first, in-radio capacity edit. That edit was later
  reverted because `phase4_temporal_radio.py` is a protected original. It was re-implemented as `rwt/cir_cache.py`, and the
  hook was shown equivalent: identical digests, 0 regenerations, 53.7 vs 53.8 s over 4 TTIs.
* **Logs and timings.** `e2e_opt/results/{baseline,optimized}_R.log` and `.../{baseline,optimized}_R/timing.json`.

**How the 34.2 → 18.8 min warm forecast was derived.** `e2e_opt/forecast.py:model`, applied to each arm's measured
`timing.json`:

* warm cohort = 4 × (collect[teacher]/4 + imitate/4) + actor part
* actor part = collect[actor] + freeze[actor] + PPO + fit[actor] + probes + checkpoint save
* The cohort-0-only critic warm start (`teacher_values`: freeze + fit on teacher data) is **excluded**.
* Baseline: 4 × 218.7 + 1,179.3 = 2,054 s = 34.2 min.
* Optimized: 1,126 s = 18.8 min.
* Autonomous cohort = actor part only: 19.7 → 4.7 min.
* 512 cohorts = sum over the real Curriculum schedule (51 warm, 102 taper, 359 autonomous; 367 teacher episodes).
* These are ESTIMATES built from measured stages of one cohort.

**Full patched fingerprint** (`~/ORAN_RT_Training_Optimization`, final):
`87f5f6170c67ec092a56a81d408fa33e8b8d3a73825ee674ce565f4a87902309`

The frozen tree's fingerprint `b64c782665b3e962550c3ebf72365cab767670916e7c9ef5c654beb562875a11` is unchanged.
