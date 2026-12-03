# Final independent GPT-6 Astra audit

**Verdict: BLOCKED. Full-scale six-model training is not authorized.**

Auditor: GPT-6 Astra. Date: 2026-11-10 UTC. Reviewed source SHA-256:

`ff2e9ac7ea10dc3db40016d46a1ff8f2380c64c0beedb5032e695a9f58ed1872`

I independently inspected the frozen implementation, relevant foundation/actor changes, mathematical update paths, physical chronology and packet accounting, historical evidence, acceptance gates and reproducibility mechanisms. I did not edit production source, configurations or tests. This report and its JSON companion are my audit deliverables. No implementation author supplied an approval verdict for me to adopt.

The fingerprint was recomputed independently and matches the supplied frozen value. It includes source, scripts, configuration and tests through `campaign_contract.source_fingerprint`; it excludes documentation. This is a source-tree content binding, not a cryptographic signature. Any covered code/configuration/test change requires a new fingerprint and audit.

**Packaging rebind, 2026-11-10:** Independently confirmed that the only change since the completed review is removal of one trailing LF (an extra blank EOF line) in `src/oran_scheduler/simulator/phase4_edf.py`. The file now ends with one newline. Re-adding precisely that LF in memory reconstructs the previously audited complete source fingerprint, proving all other fingerprint-covered content is unchanged. The report is rebound to the current hash above; there is no semantic change and the verdict remains **BLOCKED**.

## Authority and evidence boundary

The authoritative architecture text is `reference_text/ORAN_Phase_IV_Architecture_Finalization_2026-11-03.txt` (SHA-256 `478582c5a4886a9bd2aa2f91e06abb891be149602627481a6a7fd06c07242282`). Its substantive architecture and common-contract sections were reviewed. The supplied handoff archive contained metadata/status material; the detailed master handoff mentioned by the user was not found. I do not claim to have reviewed an absent document.

Older W/X results belong to older source/checkpoint versions. They establish historical failures or limited progress, not execution of this source. In particular, the old X result is one actor step and one value step with a zero frozen baseline and zero service prices; it does not prove sustained PPO.

## Independently executed checks

| Check | Result | What it establishes |
|---|---|---|
| `PYTHONPATH=src python -m unittest discover -s tests/acceptance -v` | 29 passed, 0 failed | Production packet/EDF/ledger cases, event RNG, NumPy return identities, launch/learning/evaluation gate behavior |
| Python AST parse under `src`, `scripts`, `tests` | 437 files passed | Python syntax only |
| `bash -n` for all checkout `.sh`, `.sbatch`, `.slurm` files | 67 files passed | Shell syntax only |
| Exact source fingerprint | Matched | Binding to the frozen tree above |
| Torch and Sionna availability | Both unavailable | Neural and physical runtime checks could not execute |

**Not executed:** Torch regressions, CUDA/Sionna physical learning acceptance, continuous/resume equivalence, and matched greedy/sampled evaluation for this source. The new synthetic T selector test was inspected but not run. There is no exemption or PASS inferred from unavailable dependencies.

## Repairs supported by source inspection

These are concrete implementation improvements. They are not performance claims.

- **Chronology and original-packet accounting:** `simulator/phase4_training_world.py:108,172,225,329` separates reset's zero-action feedback, assigns returned feedback to the next physical boundary, and consumes final closure events. `simulator/phase4_edf.py:29` sorts public eligible packets across flows before aggregation. `simulator/phase4_packet_world.py:453` uses event-keyed decoding. `simulator/phase4_objective.py:171` implements reflected debt. The executed packet checks support selected conservation and causal-visibility properties; they do not certify the full radio simulator.
- **Full-pool representation and native decisions:** `rl/portfolio/network_models.py:84` retains full E64 observations and builds all-cell values or nonlinear complete-incidence Q. Per-UE cost heads share parameters rather than using an identity-blind pooled fixed head. `rl/phase6_r_critic.py:120` adds six selected-pair statistics projected to four attention heads. `rl/portfolio/t_subset.py:139` shares one full-pool encoder between subset selection and allocation.
- **R/X/T prefix learning:** `rl/portfolio/prefix_training.py:33,119,143` constructs cell-major predecision states, uses frozen physical targets and current-prefix baselines, replays native likelihoods and supports multiple bounded epochs. Internal steps receive no additional physical discount/reward. The final guard checks finite updated policy outputs, sampled conditional K3 world KL against 0.42, and maximum sampled component log-ratio; rejected updates restore actor and optimizer. The sampled guard is not an exact population KL certificate. Entropy annealing is in `integrated_training.py:53`.
- **W:** cardinality prior, corrected backlog/pair inputs and the full-pool value path are present. `w_adaptive_vmpo.py:134,158,211` enforces ten temperature steps and projected direct-alpha ascent with step 0.01; historical `raw_alpha` now stores alpha itself. The legacy alpha optimizer argument/state is unused. Frozen-reference replay and rollback allow bounded repeated fitting without substituting PPO. None of this demonstrates recovery from greedy empty selection.
- **S:** `s_training.py:125` uses raw whole-world feedback, current-price relabeling, twin target Q, four next complete actions, independent reference prefixes, temperature fitting, bounded MPO fitting and Q-only refresh after dual changes. Post-update replay exceptions restore actor and optimizer. This is a reduced pilot implementation, not the complete S training protocol.
- **Evidence and checkpoints:** `acceptance_checks.py:27` requires accepted changed actor and value/Q updates in at least two fresh cohorts and genuine T subset choices. `checkpoint_v2.py:69,92,103` binds source/configuration, numerical packages/runtime/determinism and RNG at closed-cohort boundaries. Evaluation rejects training/dual seed reuse and records checkpoint identity and exact cold-start prices. The full-scale gate fails closed on this BLOCKED report, and the runner additionally refuses the absent full-scale driver.

Paths in this section under `simulator/` or `rl/` are relative to `src/oran_scheduler/`.

## Architecture disposition

| Model | Source disposition | Acceptance still missing |
|---|---|---|
| R | Native prefix PPO and full-pool network prefix baseline implemented for pilot | Runtime, calibrated sustained learning, full physical protocol |
| S | Native sampled-MPO/twin-Q pilot implemented | Required warm start/fill/cadence/diagnostics, runtime and Q/constraint calibration |
| W | Native V-MPO and representation/prior repairs implemented | Matched proof that greedy-empty service failure is repaired |
| X | Native goal/bundle/residual prefix PPO path implemented | Sustained fresh-cohort learning with learned useful baseline and held-out service |
| P | Causal planning interfaces, label store and objective only; execution blocked | Calibrated posterior, common-PHY scenarios, prescribed roots and complete Expert Iteration |
| T | Shared full-pool encoder and exact subset law implemented | More-than-ten-UE physical selector learning; current two-UE pilot cannot pass |

## Unresolved blockers

### A01 — P0: Exact-source neural and physical runtime acceptance is unexecuted

Torch and Sionna are unavailable in this audit environment. No neural forward/backward, integrated native learner, CUDA/Sionna run, continuous-versus-resumed run, or matched evaluation has executed for this source fingerprint. Syntax and NumPy checks cannot establish these properties.

Evidence: `tests/portfolio/test_integrated_v2.py`; `scripts/accept_phase4_gpu.sh`; `scripts/check_phase4_integrated_resume.py`.

Required closure: Run and inspect all required Torch regressions and bounded physical acceptance on the supported deterministic GPU runtime; retain raw logs, exact source/checkpoint/config/runtime identities, and nonzero exit status on failure.

### A02 — P0: Full physical campaign driver and protocol are absent

The integrated runner explicitly rejects full-scale mode after the audit gate. Its available world has only two UEs per active cell, two or three active cells, a static channel realization, 18 PRBs, and 5+4+2=11 TTIs. Forty feature slots and 21 value rows do not establish 40 active UEs or 21 simultaneous active cells. The required 273-PRB, 4096-arrival-TTI plus 512+16 drain temporal campaign and causal reporting/mobility/traffic curriculum are not implemented by this runner.

Evidence: `scripts/run_phase4_integrated.py:32`; `scripts/run_phase4_integrated.py:67`; `scripts/run_phase6_r_competitive_eval.py:53`; `scripts/run_phase6_r_competitive_eval.py:59`; `scripts/run_phase4_portfolio_world_smoke.py:63`.

Required closure: Implement the common full-size temporal driver and required workload/reporting distributions, verify physical scale and closed-cohort accounting, and independently audit its exact source before launch.

### A03 — P0: P is an interface and objective skeleton, not complete causal Expert Iteration

No calibrated 128-particle public-history posterior/common-PHY scenario backend, complete prescribed root generator, causal 16-TTI rollout teacher, student-state collection/fitting loop, or empirical fresh tail-value iteration is supplied. P is explicitly disabled. Additionally, the skeleton instructs backend root deduplication, contrary to P.6 requiring seeded order and recording duplicates; this must be resolved when completing P.

Evidence: `src/oran_scheduler/rl/portfolio/p_training.py:17`; `src/oran_scheduler/rl/portfolio/p_training.py:37`; `src/oran_scheduler/rl/portfolio/p_training.py:57`; `src/oran_scheduler/rl/portfolio/integrated_training.py:92`; `scripts/run_phase4_integrated.py:35`.

Required closure: Complete and calibrate the causal backend and full Expert Iteration path, preserve specified proposal semantics, demonstrate no live-hidden-state/RNG leakage, independent search/validation streams, teacher improvement and student transfer on held-out physical rollouts.

### A04 — P1: Missing CSI still automatically removes otherwise eligible actions

R intersects action legality with edge_valid; W does the same for group membership and X for legal bands. S/P allocation and T allocation inherit the R-related physical path. This violates the explicit common requirement that missing CSI alone must not ban a UE. No audited common report-cache/physical fallback is supplied.

Evidence: `src/oran_scheduler/rl/phase6_r_actor.py:282`; `src/oran_scheduler/rl/portfolio/w_actor.py:48`; `src/oran_scheduler/rl/portfolio/x_actor.py:139`; `reference_text/ORAN_Phase_IV_Architecture_Finalization_2026-11-03.txt:517`.

Required closure: Define and implement one causal reported-information fallback across actors, transmitter and baselines, then test missing-report cases without oracle CSI, illegal grants or silent demand exclusion.

### A05 — P1: W greedy-empty failure has not been shown repaired

Historical four-scenario matched evidence gives W initial and trained 0 timely bytes / 6144 offered, versus reported SU-PF 4480 / 6144. Historical diagnostics identify greedy empty argmax despite legal nonempty groups, including 378 such choices in a scenario. New cardinality prior/features/critic/V-MPO changes are source repairs, not evidence of recovery. No matched greedy-and-sampled result exists for this frozen implementation.

Evidence: `evidence/evidence/ORAN_W_V11_MATCHED_20261110_083706/summary.json`; `evidence/evidence/u1472438/ORAN_W_V12_DIAG_20261110_090524.json`; `src/oran_scheduler/rl/portfolio/w_actor.py`; `scripts/evaluate_phase4_integrated.py:71`.

Required closure: Run fresh sustained W training and matched held-out greedy AND sampled evaluations against initialization and declared baselines; retain legal-empty diagnostics, prior schedule and fixed price identities. Demonstrate useful physical service; finite gradients and sampled mass are insufficient.

### A06 — P1: T selector has no meaningful physical learning acceptance

The available physical workload has two UEs, so selecting min(10,n) is deterministic. The new greater-than-ten-UE score-gradient regression is synthetic and unexecuted. The learning gate correctly refuses T without genuine subset decisions; the existing GPU acceptance workload therefore cannot qualify T.

Evidence: `scripts/run_phase6_r_competitive_eval.py:53`; `src/oran_scheduler/rl/portfolio/acceptance_checks.py:46`; `tests/portfolio/test_integrated_v2.py:135`.

Required closure: Provide physical cohorts with more than ten eligible UEs, preserve full-pool omitted-user costs, verify selector and allocation credit/entropy/replay, and demonstrate accepted updates and service over fresh cohorts.

### A07 — P1: Sustained native learning, value/Q calibration and service constraints remain unproved

The new R/X/T prefix, W V-MPO and S MPO code has no exact-source runtime evidence. S uses a declared pilot warm fill of 22 world transitions and one sampled update per closed cohort, not the required 4096 warm fill and one Q update per world transition; acceptance configurations use reduced candidate/batch counts. Required S demonstration initialization, candidate effective-sample-size intervention, full protocol cadence and calibration remain incomplete. The legacy X evidence was only one actor/value step with zero frozen baseline and zero service prices. New nonzero-value/changed-parameter gates are necessary conditions, not learning or constraint proofs.

Evidence: `src/oran_scheduler/rl/portfolio/integrated_training.py:83`; `src/oran_scheduler/rl/portfolio/s_training.py:125`; `src/oran_scheduler/rl/portfolio/acceptance_checks.py:27`; `evidence/evidence/u1472438/ORAN_X_V13_PREFIX_20261110_093607.json`.

Required closure: Complete required schedules and diagnostics; verify frozen targets, native likelihoods, trust constraints and rollback; obtain sustained accepted actor and trained critic/Q updates over fresh cohorts, empirical value/Q calibration and held-out original-demand constraint measurements across seeds.

### A08 — P1: Repeated external feedback is rejected rather than processed idempotently

The objective ledger expressly forbids idempotence and raises on repeated offered/completion/failure events. The current internally generated path intends exactly one delivery and has conservation checks; this finding is an external/event-boundary contract gap, not evidence of existing double reward. The specification requires idempotent arrived-ACK processing.

Evidence: `src/oran_scheduler/simulator/phase4_objective.py:55`; `src/oran_scheduler/simulator/phase4_objective.py:149`; `src/oran_scheduler/simulator/phase4_training_world.py:175`; `reference_text/ORAN_Phase_IV_Architecture_Finalization_2026-11-03.txt:2956`.

Required closure: Provide and test an idempotent event-ingress boundary keyed by immutable event/attempt/packet identities, while still rejecting contradictory events and preserving exactly-once original-payload accounting.

### A09 — P1: Reproducibility and evaluation qualification remain incomplete

Source/config/RNG/runtime-bound cohort checkpoints and exact comparison scripts are implemented but not executed. CPU requirements use lower bounds, not a validated numerical environment lock. Matched evaluation deliberately uses cold-start fixed 0.1 service prices and reported SU-PF, not calibrated constraint evaluation or Nokia MU PF-Greedy. No full workload matched multiseed result, radio-shift robustness, target-hardware latency or complete six-model evidence exists.

Evidence: `src/oran_scheduler/rl/portfolio/checkpoint_v2.py:69`; `src/oran_scheduler/rl/portfolio/checkpoint_v2.py:103`; `requirements-phase4-cpu.txt`; `scripts/evaluate_phase4_integrated.py:77`.

Required closure: Retain a validated exact dependency/runtime manifest, demonstrate exact continuous/resume equivalence, then complete declared baseline/price/scenario/multiseed/robustness evaluations and applicable performance qualification without conflating pilot checks with scientific results.

## Machine gate and reopening

The JSON companion sets `auditor` to `GPT-6 Astra`, `verdict` to `BLOCKED`, the exact source SHA-256 above, and a nonempty `unresolved_blockers` array. Required evidence flags are:

| Flag | Value |
|---|---|
| source_audit | true — review performed, not approval |
| torch_regressions | false |
| cuda_acceptance | false |
| resume_equivalence | false |
| matched_greedy_and_sampled | false |
| full_21_cell_physical | false |
| causal_planner | false |

`campaign_contract.require_full_scale_audit` must reject this report. The available CPU checks, future finite gradients, or a successful bounded launcher are insufficient to authorize full-scale work. Resolve the source/protocol blockers, produce runtime and matched physical evidence, and obtain a new independent review bound to the resulting exact source. This audit does not assert exhaustive bug absence or a six-model scientific result.

Signed as the independent reviewing agent: **GPT-6 Astra — BLOCKED**.
