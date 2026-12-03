# O-RAN Phase IV engineering completion tracker — 2026-11-11

**This is a development release, NOT a final audit or full-scale launch approval.**

## Verified from supplied CHPC evidence before these changes

- Six separate-CPU/GPU worker cold-start traces matched for R/S/W/X/P/T on `cuda:0`, 42 acceptance tests and four RNG tests passed in the prior source.
- T's real 10-of-12 subset actor updated on original-packet feedback and two CUDA checkpoint branches matched byte-for-byte after continuing to cohort 2.
- S's corrected twin-Q/sampled MPO completed 3 physical cohorts, with accepted actor/Q updates in cohorts 1–2.
- Bounded 21-cell/one-UE and 2-cell/40-UE/273-PRB physical probes and 21x40/4624-TTI **predetermined-transport accounting** passed on a preceding source.
- Full 21x40x273x4624 real-Sionna campaign, full S schedule, service-dual updates, P calibration and student transfer, and final independent audit have NOT been demonstrated.

## Implemented in this release

1. **P.6 finalized root-proposal ranking and safe duplicate physical-score reuse:** correct top-eight-by-search-mean including baseline, without filtering repeated allocations. The 32 candidate indices remain distinct teacher examples; duplicate-allocation metadata is preserved. Exact identical canonical root actions under the same independent search/validation scenario seeds share physical rollout scores, avoiding repeated hypothetical reconstruction while retaining the intended P2 target multiplicity. A 32-identical-proposal test executes only 16 physical score evaluations instead of 320. Five dedicated tests pass.
2. **P computation-accounting instrumentation:** count physical history replays, reconstructions, posterior-particle reconstructions, and candidate-scenario evaluations in P's output. This does not accelerate the planner.
3. **Analytical physical planning cost bound:** reproduce P's 128 particles, 32x8 search, 8x8 validation, 16-TTI horizon and 128 labeled student states per 2048 TTI iteration. The *current reconstruction-per-evaluation implementation* implies ~59.4 million hypothetical physical-world TTI advances per iteration before radio setup overhead. Fifty iterations imply ~2.97 billion hypothetical physical-world TTI advances. These are operation counts, **not measured wall time**.
4. **Bounded 21-cell physical dimension gate:** stage `21cell-radio` (21x1x18), then `21cell-pool` (21x40x18), finally explicit opt-in `21cell-fullband` (21x40x273). Every stage has exactly three TTIs, uses the shared physical coupling/PF path, checks per-cell executed links and ledger closure, and records CUDA peak allocated/reserved memory, host RSS, wall time and source hash. Full-band stage requires `--acknowledge-heavy` and an external Slurm walltime cap.
5. Unit tests check all finite-stage boundaries, P cost accounting, candidate selection, and duplicate-score reuse. Local run: **52 passed** (`tests/acceptance` + new P finalist tests). No new Sionna CUDA execution was possible here.

## Big remaining blockers, ordered by cost/risk

| Priority | Blocker | Why it matters | Gate to close |
|---|---|---|---|
| P0 | **P history reconstruction explosion** | 128 particle hypotheses + up to 320 unique search/validation evaluations each recreate the entire physical past for every label root. Exact duplicate root scores are now reused, but distinct roots still each reconstruct history. | Design and test independent hypothetical-prefix checkpoint/fork/replay caching, with paired scenario-order invariance, causal/no-hidden-state tests and exact public queues/ACK replay. Benchmark actual root operation counts and GPU time. Do **not** clone the live hidden channel. |
| P0 | **P prequential report/ACK calibration** | Extremely low observed ESS in prior experiment; no held-out passing calibration. | Independent held-out CSI+ACK calibration on sufficient positive/negative events, then teacher-vs-student physical improvements and transfer on unseen physical seeds. |
| P0 | **P training-label coverage and proper iteration schedule** | Current pilot captures one early root per cohort; frozen design calls for 128 evenly spaced student states/2048 real TTIs, four iterations retained, full 16-TTI causal lookahead. | Provide genuine multi-root causal capture and 128-state iteration with bounded scenario-world reuse before attempting full P. |
| P0 | **21x40x273 combined real PHY feasibility** | Only separate reduced cases have been measured; exact full configuration may be computationally prohibitive. | Complete all three bounded staged probes; record Sionna peak memory and elapsed time, including failure/timeout and resource contracts. Do not extrapolate from 2-cell probes. |
| P1 | Full temporal PHY duration | Full 4,624-TTI real channel+HARQ runs across 21x40x273 not verified. | Closed-end whole-cell accounting, latency/memory scaling, runtime estimates and continuation at true block boundaries. |
| P1 | Original training schedules | S full replay warm-fill/cadence, four frozen dual cohorts, 21x43 constraints, P label schedule still reduced or pending. | Distinct algorithm-preserving unit+bounded physical acceptance for each scheme; test source-bound cohort checkpoint resumes. |
| P1 | Model deployment/performance | Earlier X greedy zero service in one held-out seed and W greedy-empty issue; no matched revised-source result. | Later matched held-out greedy/sampled and SU/MU baselines with original-packet ACK outcomes; no manufactured nonempty grants. |
| Release gate | Mandatory independent Astra audit | This source is new and not approved. | Full GPU evidence, independent exact-source audit PASS, no unresolved P0 issues, then and only then full-scale jobs. |

**Do not purchase additional Astra credits simply to rerun tests.** The next autonomous work session should focus primarily on causal hypothetical-world branch reuse and P multi-root iteration, plus full-size PHY profiling and original training cadence. Independent audit must be a different session from implementation.
