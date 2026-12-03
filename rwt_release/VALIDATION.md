# Actual validation evidence

Final executable-source fingerprint: `84c5aca269c50ca9df05ecdc0e002f262df6edc53a92c26b8c70c41c51df9c1e`.

Environment: Python 3.12, PyTorch `2.13.0+cpu`, installed real Sionna, no CUDA GPU. Actual runner provenance is included with each resume fixture. CHPC is unavailable and no Slurm job was submitted. Historical source test counts were not reused as evidence.

## Regression and import/syntax checks

Final selected CPU-compatible regression: **264 passed, 7 skipped, 0 failed**, 130.19 seconds. Seven skips are three new R/W/T real-CUDA tests, one legacy W CUDA rank test, one R PPO CUDA test, two R actor CUDA tests. Exact command (from release root):

```bash
export PYTHONHASHSEED=0 PYTHONPATH=src:tests/rl:tests/portfolio:tests/simulator:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest tests/rwt tests/portfolio tests/rl/test_phase6_r_prefix_ppo.py tests/rl/test_phase6_r_actor.py tests/acceptance --ignore=tests/portfolio/test_temporal_engineering_gpu.py -q -rs
```

The executed interpreter was `/workspace/scratch/7c1fccd1ac13/continuation/venv/bin/python`; CHPC commands use its existing `oran_scheduler` interpreter. Evidence: `evidence/regression_cpu_final.log`.

A preceding broader invocation, without the explicit ignore, returned **263 passed, 7 skipped, 3 failed**. All three failures are in unchanged `test_temporal_engineering_gpu.py`, which requests `cuda:0` unconditionally. Each failed during CUDA initialization with `Torch not compiled with CUDA enabled`, before the intended simulation. They are **not passed**, and the file was not edited to hide this. Evidence: `evidence/regression_broad_unavailable_cuda.log`. The final regression adds the MU-retry teacher regression test and excludes that known device-only module. An earlier narrower run returned 227 passed, 6 skipped; it is not substituted for final evidence.

343 Python files parsed successfully, 21 new RWT configurations validated, nine new RWT shell/Slurm files passed `bash -n`. Native imports and strict runtime checkpoint creation executed in unit and physical tests. No syntax-only check is described as a physical test.

## New focused test coverage

`tests/rwt/test_contracts.py` covers exact curriculum rounding/withdrawal, actual Adam LR taper, labelled data separation, R/W/T native teacher conversion, every W group cardinality, legal masks, genuine versus forced STOP, exact unordered subset normalization and gradient identity, delayed physical GAE, lambda=0/.95/1 controls, nonterminal bootstrap, internal telescoping, 44-component common value units, baseline initialization/greedy parity, actor Adam serialization/next-step parity, strict runtime/source/config load contracts, overwrite refusal, gate bounds, unchanged original files, and the overlapping MU-HARQ teacher seed correction. Existing relevant R/W/T/native bridge and other architecture regression tests were executed as shown above.

The native default-path source is preserved. Only the supported action-input extension in `world_policy.py` changes an original file. No monkeypatch was used in the runner or production training/PHY logic.

## Real-Sionna CPU execution

The `scripts/check_rwt_resume.py` commands below execute the complete integrated path: public PF selection, actual physical teacher episode, exact native imitation, optional teacher-policy MC critic initialization, fresh sampled actor episode, native PPO or V-MPO, frozen-target critic fit, immutable checkpoint, new-process load, and report generation. Each fixture has one active cell, 7 physical TTIs/cohort and two injection TTIs. R/W have two UEs; T has 12. These are deliberately small engineering fixtures, not the main five-cohort pilot and not scientific convergence runs.

```bash
for a in r w t; do
  python scripts/check_rwt_resume.py --config "configs/rwt/smoke/${a}_resume_smoke.json" --output "../resume_${a^^}" --device cpu
 done
```

Each completed check runs direct two cohorts plus split one plus resumed one: **28 main TTIs and 28 teacher TTIs**, independently counted per architecture. The comparison is exact, not tolerance-based. It covers contract, learner (all modules and optimizers), curriculum, initial actor, initial critic, prices, full cohort reports, teacher TTI count and all captured RNG state. **R, W and T all passed every exact comparison.** Results are in `evidence/resume_{R,W,T}/resume_comparison.json` and the corresponding logs. Detailed first-two-cohort JSON/report/provenance are retained; test checkpoint binaries are not packaged as user training checkpoints.

First direct fresh-actor cohort diagnostics from this release:

| Architecture | Accepted native update | Behavior replay maximum error | Other mechanics evidence |
|---|---|---:|---|
| R | yes | 0 | gradient norm 5.371906; 72 genuine teacher labels |
| W | yes | exact native replay tests | actor gradient norm 19.636995; exact KL after 0.000127983; 36 genuine teacher labels |
| T | yes | 0 | selector gradient norm 0.149365; selector head changed; 12 eligible UEs; 218 genuine teacher labels |

W's tiny first cohort has one elite TTI (ESS=1). This is not evidence of a rich group ranking. The larger supplied pilot and held-out calibration are needed. Accepted updates and changing parameters establish mechanics only.

An additional standalone T MU-PF teacher/CE smoke ran seven real physical TTIs and exercised overlapping MU-HARQ retries. It offered 1,536 original bytes, delivered 576 timely bytes and classified 960 failed bytes; 29 actual transport blocks were scheduled. It exposed a real integration error in the first version of the new teacher adapter: the legacy SU helper rejected overlapping retry RBGs. The corrected new adapter zeroes the reserved-band seed scores and lets the unchanged native bridge handle every retry. The focused regression and subsequent physical run passed. Evidence includes the initial failure and fixed run. The baseline helper and PHY were not modified.

The new collector checks actual public ACK/NACK counts against packet-world totals, including closure, and refuses to report an episode with omitted feedback, pending HARQ or unresolved original demand. Every closed cohort reconciles original offered=timely+failed bytes, physical reward, all 43 costs, and all 21 cell closures.

## Evaluation workflow smoke and scientific result

The complete one-seed R evaluation runner executed six matched policies, seven TTIs each: **42 extra evaluation TTIs**. It loaded the immutable checkpoint after the two small smoke-training cohorts. Command:

```bash
python scripts/run_rwt_pilot.py --config configs/rwt/smoke/r_resume_smoke.json --resume ../resume_R/direct/cohort_002.pt --output ../evaluation_R_smoke --device cpu --evaluate-only --one-seed
```

On that tiny scenario (seed 28111907), initial/trained greedy both delivered **0/256 timely original bytes**; initial/trained sampled both delivered 128/256; SU-PF delivered 128/256; MU-PF delivered 64/256. These are honest local smoke outcomes, not the intended 80-TTI pilot and not a matched architecture-wide generalization result. They **do not show learned greedy improvement**. No setting was tuned in response. This seed is now examined for the small smoke protocol; it must not be presented as universally untouched data. The second configured holdout remains unexamined here. Freeze any subsequent CHPC settings and obtain additional new seeds before an independent generalization claim.

A separate seven-TTI physical T PF-shortlist control completed (512/1,536 timely original bytes) and checks that the trained allocator can execute with an externally forced PF subset through the supported native action input; it is evaluation-only and cannot enter on-policy training. Evidence: `evidence/physical_T_pf_shortlist.json`.

## Device and scientific limits

- Real Sionna CPU execution is verified; no CUDA or CHPC execution is claimed.
- Exact CPU cohort-boundary resume does not establish GPU resume. Run all three supplied GPU checks in the same environment/device class before pilots.
- No historical 669 MB checkpoint was accessed, edited or required.
- No full five-cohort 80-TTI CHPC pilot, six-seed physical sweep, full-scale training campaign, job submission or automatic merge was performed.
- Short source tests include existing bounded common-network checks; they do not open the full-scale authorization gate.
- Prior S results, historical R/W/T percentages and source test counts are not attributed to this release.
- Policy improvement, superior T selection, useful W group ranking and constraint feasibility remain unestablished. R's tiny evaluated greedy control still provides zero service.
- PHY predictions versus actual interference remain an explicitly logged common limitation. No silent PHY repair or altered physical reward was used.

A custom direct-module evaluation attempt was correctly rejected by strict inventory provenance: its import path enumerated the source egg-info once, whereas the supported CLI startup enumerated it twice. Reusing the exact CLI import/environment startup passed unchanged strict validation. No inventory comparison was disabled and no checkpoint was modified. Use the supplied entry points and preserve PYTHONPATH between creation and resume; direct ad-hoc module loading is outside the tested contract.
