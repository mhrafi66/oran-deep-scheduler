## Current reproducibility repair

The November 11 repair and validation commands are in [REPRODUCIBILITY_REPAIR.md](../REPRODUCIBILITY_REPAIR.md). The current [architecture evidence tracker](REPRO_TRACKER.md) supersedes the historical status below.

# Implementation and verification tracker

Status vocabulary: **source implemented** means code exists and was statically reviewed; **core verified** means the named non-neural production test ran; **unverified** means no new Torch/GPU execution; **missing** means the capability is absent. No row below authorizes full-scale training.

| Area | This delivery | Evidence actually obtained | Remaining acceptance / limitation |
|---|---|---|---|
| Source provenance | All 540 original snapshot files hash-matched; three research PDFs and original evidence retained | Snapshot SHA256 comparison | Detailed master handoff was not attached/found; reconcile when supplied |
| Algorithm identity | R/X/T prefix PPO; S sampled MPO; W V-MPO; P causal Expert Iteration | Strict config rejection test, source audit | Do not use declared fallback algorithms without explicit experiment change |
| R | Native eight-stage replay, full joint-prefix 44-head critic, repeated PPO, physical GAE | Source implemented; NumPy target oracle passed | Torch runtime, gradient estimator oracle, sustained physical improvement, full budget unverified |
| S | Full-incidence world Q twins/targets, raw component replay, four next actions, sampled MPO, independent KL prefixes, dual refresh | Source implemented | Torch runtime, Q ranking/calibration, 4096 warm fill / 32 candidates / 32 batch / update-data 1 full schedule unverified or absent in pilot |
| W | Whole-group legal mask/prior, equivariant observation V, exact world KL, ten eta steps, projected alpha, multi-epoch update | Source implemented; independent static review | Old greedy-empty failure remains; no newly trained checkpoint or matched recovery; exact feature encoding deviations remain in audit |
| X | Goal/bundle contexts, 16 native factors, causal joint prefixes, repeated fresh-cohort PPO, value fitting | Source implemented; target telescoping numerical oracle passed | New Torch tests and sustained PPO physical learning not run; no claim that positive gradients imply learning |
| P | Protocol and orchestration for 128 particles / 32 proposals / 8 search / 8 validation / 8 finalists / 16 TTIs; clipped P2; 4-iteration labels | Source implemented only | Calibrated posterior, physical backend, P.6 seeded proposal/duplicate-handling correction, nonanticipation, iterative fitting and checkpoint integration missing; runner refuses P |
| T | Shared full-pool E64, exact unordered subset DP, subset + 8-stage prefix PPO | Source implemented; new >10-user structural test written, not run | Current physical pilot has only two eligible users and cannot exercise selection; acceptance correctly fails T coverage |
| Packet feedback | A_t returns events arriving at t+1; initialization costs separated; final boundary processed | Source corrected; original Torch world tests updated, not run | Real full-world end-to-end transition test needs Torch/Sionna |
| Completion/accounting | Original bytes only, ACK visibility, deadline-before-ACK case, partial bytes, overflow demand preserved | Core production tests passed | Imported/retried duplicate event ingestion remains non-idempotent; bounded internal simulator emits unique events |
| EDF | Merge packet deadlines across flows before packing | Two production EDF cases passed | Integration under real physical sizing unverified |
| Decode reproducibility | RNG keyed by physical seed/domain/cell/UE/TTI; unrelated schedules cannot consume the target UE's draw | Production schedule-invariance tests over 20 seeds passed | Full channel/arrival/exploration seed namespace and temporal scenarios not yet certified |
| Causal features | Reflected debt, pause ineligible streak, schedulable packet flag, active original-demand fraction | Debt production regression passed; remaining source review | All feature definitions and missing-CSI fallback still need complete physical verification |
| Critic structure | Full40 E64; shared per-UE heads; all21 cells; two action attention blocks with incidence/rank and six co-occupied pair features | Source implemented; equivariance and same-marginal Q tests written | Neural tests unexecuted; legacy critics remain historical paths, not blanket-certified |
| Physical targets | FP64 physical GAE, all21 scalarization, lambda=1 MC, truncated bootstrap, zero-time prefix telescope | Six NumPy numerical tests passed | Differentiable neural integration unexecuted |
| Checkpoint/resume | Atomic closed-cohort save; source/config/runtime binding; full RNG/model/optimizer/replay/dual state; safe deserialization | Source implemented; comparator and tests written | Exact continuous/resume GPU comparison unexecuted; no mid-cohort restart support |
| Service duals | Fixed physical identity layout within pilot; four frozen-policy fresh cohorts; original demand includes initialization | Source implemented | Pilot cadence 22 TTIs (S 16384) is reduced; full 16384 temporal-block protocol unverified |
| Evaluation | Matched initial/trained greedy/sampled and existing SU-PF; no train/dual seed overlap; checkpoint SHA and exact fixed prices | Provenance/overlap gate tests passed | No new physical results; four pilot scenarios and cold-start prices are insufficient for final paper claims |
| Acceptance | Requires accepted changed native actors and trained critics/Q in >=2 fresh cohorts; rejects T deterministic-only selection | Seven adversarial gate cases passed | Necessary conditions only; cannot prove RL correctness or improvement |
| Slurm | Six independent pilot configs/scripts; six reserved full-scale configs/scripts | All 12 configs and 13 shell scripts syntax-checked | Not submitted; P/T expected blocked as described; full21 temporal driver missing |
| Final audit | Independent GPT-6 Astra source review of final fingerprint | `FINAL_ASTRA_AUDIT.md/json` | BLOCKED; runtime, architecture and research acceptance blockers remain |

## Preserve the W failure as evidence

The supplied W v1.2 diagnostic shows zero greedy service on all four held-out seeds. Each diagnostic includes 378 decisions with a legal nonempty group, yet greedy chose empty in all of them; trained empty margins increased versus initialization. The matched v1.1 evidence reports 0/6144 timely bytes for W and 4480/6144 for the existing SU-PF comparator. These are original-version observations, not measurements of this modified source. The source corrections are hypotheses for repair; neither the cardinality prior nor a sampled return establishes greedy recovery. Empty may not be masked away to manufacture a passing result.

## Required order for continued work

1. Supply/reconcile the missing master handoff; execute all neural tests and investigate failures without weakening architecture contracts.
2. Run single-architecture bounded continuous/resume acceptance with environment snapshots. Keep evidence and failures.
3. Implement temporal common-radio workloads, meaningful T selection, missing-CSI fallback and remaining exact feature/ledger contracts. Extend checkpoint boundaries only with full state recovery.
4. Demonstrate sustained X/R/W updates and matched deployment behavior; diagnose W empty margins and sampled/greedy gaps. Validate S joint-Q ranking and replay relabeling. Implement P's calibrated causal backend and its independent teacher-improvement/nonanticipation tests.
5. Complete the real 21-active-cell driver, original rollout/minibatch/dual schedules, independent seed jobs and final held-out protocol. Reserved configs are not this implementation.
6. Freeze source, tests, configs and resolved environment; repeat final independent GPT-6 Astra audit. Full-scale launch remains prohibited until every gate passes for that exact tree.
