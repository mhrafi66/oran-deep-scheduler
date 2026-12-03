# O-RAN Phase IV — Full Engineering Upgrade of Architectures R, W, and T: PF-Guided Bootstrapping, Delayed Physical Reward Learning, Real Sionna Integration, and CHPC Acceptance

## Assignment type: FULL IMPLEMENTATION, INTEGRATION, TESTING, AND EXPERIMENT PREPARATION

You are continuing my O-RAN Phase IV deep reinforcement-learning research project.

We have six distinct scheduling architectures: R, S, W, X, P, and T.

Architecture S is currently being developed by a separate Claude agent. That effort is integrating PF warm-starting, four-physical-TTI Retrace, and two alternative STOP-learning mechanisms.

**Your independent assignment is to improve the three other architectures that have demonstrated nonzero trained-greedy delivery in historical pilots: R, W, and T.**

We want to investigate and repair two potentially important training weaknesses:

1. Insufficiently informative exploration and unstable early actor/critic learning.
2. Poor temporal assignment of delayed physical packet-completion outcomes.

Our working hypotheses are that suitable PF-guided bootstrapping may provide useful early experience, and that improved multistep return learning may make the actor and critic more responsive to actual packet outcomes.

**These are hypotheses, not established diagnoses.**

Your job is to verify their relevance, implement scientifically appropriate improvements, and deliver three independently trainable, testable, CHPC-ready implementations.

This is not a request for another roadmap or architecture brainstorming exercise.

Do the engineering work.

---

# 1. Required source material and precedence

Read all attached materials completely.

The source hierarchy is:

1. Latest verified source export from `~/oran-phase4-integrated`.
2. `ORAN_Phase_IV_Architecture_Finalization_2026-11-03.pdf` — authoritative frozen architecture specification.
3. `ORAN_Six_Architectures_Illustrated_Technical_Handbook.pdf` — explanation and technical comparison.
4. `ORAN_GPT6_ASTRA_MASTER_HANDOFF_2026-11-10.md` — historical engineering constraints and evidence.
5. Latest R/W/T training reports, historical logs, checkpoints and source fingerprints.
6. Older integrated implementation archives, solely for source comparison where relevant.

If documents disagree with the current source, explain the disagreement rather than silently reconciling it.

If the latest source has changed since the documents were produced, record the source fingerprint, Git status and relevant differences.

Do not work from the outdated September codebook when a newer integrated worktree is available.

Do not assume earlier claimed test counts establish current correctness.

---

# 2. Scope and source isolation

You are responsible for R, W and T only.

Do not modify the ongoing Architecture S development.

Do not alter Architecture X or P.

Do not change the corrected simulator's physical model, packet ledger, HARQ implementation, QoS reward or public observation semantics.

Use a **separate versioned worktree or extracted source directory**, with an original-source hash and explicit changed-file inventory.

Keep all original baselines available.

At the end we must have:

- Original R, W and T reference implementations.
- Improved R, W and T implementations.
- Independently runnable training configurations.
- CPU and CUDA acceptance tests.
- Matched evaluation scripts.
- Independent CHPC Slurm workflows.
- Deterministic checkpoint/resume contracts.

Do not overwrite previous experimental checkpoints or results.

No full-scale GPU training submission is authorized by this assignment.

---

# 3. Scientific background and existing evidence

The original project investigates packet-aware MU-MIMO scheduling with:

- A 21-cell Sionna network.
- Ten-UE downstream candidate shortlists, with a full 40-UE admitted pool where applicable.
- Up to eight co-scheduled UEs per RBG.
- UE rank at most two.
- Up to 16 spatial streams.
- 18 RBG allocation decisions.
- Imperfect and delayed CSI.
- Queueing and packet deadlines.
- Transport-block sizing and physical link adaptation.
- HARQ ACK/NACK.
- Timely completion of ORIGINAL packets.
- 43 signed QoS cost components per cell.

The learning objective is the original scalarized network reward with correctly indexed service prices.

Partial packet transmission is not a new reward.

Prediction of successful transmission is not confirmation of physical packet delivery.

The future true channel and undisclosed ACK results must never enter a deployed actor observation.

### Historical results

Some previous pilot campaigns reported approximate trained-greedy timely delivery:

- Architecture R: 27.18%.
- Architecture W: 10.41%.
- Architecture T: 39.75%.

These results were obtained in historical pilots and are **not established as a single matched evaluation under identical settings**.

Earlier W campaigns also produced zero greedy transmissions because the empty group was the most probable individual action, even while nonempty groups collectively had substantial probability mass.

R previously showed little change in greedy allocations across some training campaigns, despite changes in stochastic action traces.

T demonstrated nonzero service, but its exact shortlist learning, critic quality, and robustness remain research questions.

Do not assume all three are stable or already learning intelligently.

Do not optimize for merely surpassing these unverified historical numbers.

---

# 4. Preserve the three distinct architectures

## Architecture R — Relational Parallel Scheduler

R uses:

- E64 relational encoder.
- Prefix-aware D64 decoder.
- Eight spatial construction stages.
- Eighteen parallel UE-or-STOP decisions per stage.
- Exact legal categorical action traces.
- Full-pool, 44-component prefix-value critic.
- On-policy PPO.
- Primal-dual constrained learning.

R's defining characteristic is a relational state representation with parallel RBG decisions.

Preserve PPO rather than converting it into sampled MPO or a generic Q-learning implementation.

Do not replace its prefix critic with S's twin full-allocation Q critics.

## Architecture W — Whole-Group Parallel Scheduler

W selects an entire unordered MU-MIMO user group for each RBG.

Its action space includes up to 1,013 possible groups, including the empty group.

It uses:

- E64 relational features.
- A nonlinear whole-group scorer.
- Exact masked group probabilities.
- An observation-value critic.
- On-policy V-MPO.
- Fresh physical trajectories.
- GAE-based advantage estimates.
- KL-constrained actor improvement.

Preserve W's defining complete-group selection.

Do not replace it with sequential UE insertion or a categorical STOP gate.

The empty group is a legitimate physical action.

Do not forbid it merely to make greedy evaluation transmit.

## Architecture T — Completion-Aware Shortlist Hierarchy

T learns which ten UEs are shortlisted from the full eligible population, then applies an R-like downstream allocator.

It uses:

- One shared relational encoder.
- Exact-size unordered subset selection.
- Conditional-Bernoulli subset probabilities.
- A numerically stable O(nk) normalization algorithm.
- Exact subset likelihood.
- R-like spatial allocation over the selected subset.
- Joint hierarchical PPO.
- A full-pool critic and original-service obligations.

Its scientific purpose is to improve the candidate shortlist beyond fixed PF selection.

**Do not turn T into a permanently PF-controlled shortlist.**

The learned selector must remain capable of choosing users excluded by PF whenever their expected physical/QoS contribution justifies selection.

Preserve exact subset likelihood, legal cardinality, stable UE identities, and all-pool service accounting.

---

# 5. First mandatory task — Audit the existing learning systems

Before coding changes, inspect the real implementations of R, W and T.

For each architecture determine:

1. Whether training uses actual completed physical packet reward.
2. Whether the critic target includes delayed ACK outcomes correctly.
3. Whether GAE is implemented with proper physical-time discounting.
4. Whether internal spatial construction stages incorrectly advance the discount clock.
5. Whether rollout boundaries are confused with true environment terminals.
6. Whether short acceptance cohorts are improperly treated as final packet deadlines.
7. Whether critic normalization damages reward-versus-cost semantics.
8. Whether scalarized advantages use the correct multiplier vector.
9. Whether actor gradients have the intended direction.
10. Whether sampled trace log probabilities match exact replayed actions.
11. Whether PPO/V-MPO updates are genuinely accepted and change actual action preferences.
12. Whether critic learning generalizes across fresh physical cohorts.
13. Whether greedy policies differ meaningfully before and after learning.
14. Whether the actor prematurely chooses STOP or empty groups.
15. Whether excessive MU-MIMO depth reduces physical ACK success.

Distinguish:

- A problem verified directly in source.
- A problem established by reproduced experiment.
- A suspected weakness.
- An existing mechanism that is already correct.

**Do not replace a working return estimator just because a new algorithm sounds more sophisticated.**

Deliver an initial source-grounded audit table, and then proceed directly with the implementation warranted by that audit.

---

# 6. D1-RWT — Architecture-compatible PF warm-starting

We want the benefits of the previously selected Architecture S D1 idea, but adapted to PPO and V-MPO.

### Motivation

An immature actor may generate poor allocations that provide few informative successful packet completions.

A PF teacher can produce legitimate initial examples, allowing the actor to learn the scheduling action space before relying entirely on its own policy.

PF experience can also provide real return targets that help initialize a value critic.

However, PF is not an oracle and may be suboptimal for the packet-aware objective.

The learner must eventually become independent.

### Proposed curriculum

Use the following configurable starting schedule, subject to short-pilot rounding:

- First approximately 10% of training: strong PF guidance, initially targeting 80% teacher-controlled collection.
- Next approximately 20%: taper guidance and demonstration weight to zero.
- Final approximately 70%: no PF-controlled policy collection or imitation.
- Continue independent PPO/V-MPO updates on valid actor-generated on-policy data.
- Allow the critic to learn from valid observed physical outcomes.
- Preserve a separate unmodified baseline.

These percentages are a starting experimental curriculum, not permission to violate on-policy mathematics.

### Critical distinction: PPO/V-MPO versus S's off-policy MPO

R and T use PPO.

W uses on-policy V-MPO.

Therefore:

**Do not blindly include PF-generated actions in ordinary PPO/V-MPO actor updates as if those actions came from the current stochastic actor.**

Correct alternatives include:

- Supervised imitation of teacher actions using actual teacher labels.
- Actor-controlled, fresh on-policy physical rollouts for PPO/V-MPO.
- Critic warm-starts using valid physical return targets from PF trajectories, with clearly defined off-policy limitations.
- Any additional off-policy actor correction only if explicitly derived and justified.

At minimum, separate:

`teacher_demonstration_data`

from

`actor_on_policy_rollout_data`.

The collector must record their origins.

Do not use a fabricated PPO ratio for a deterministic PF action.

Do not represent a teacher action as a stochastic actor sample if it was not.

### Critic warm-start from PF experience

A potential advantage is training the critic on actual physical outcomes from PF trajectories.

But use care:

A Monte Carlo return from PF execution estimates a return under the PF continuation policy.

It is not automatically an unbiased target for the current actor's state value.

If PF data is used for critic warm-starting, either:

- Explicitly train an initial teacher-policy value estimate and adapt it using fresh actor data; or
- Use a theoretically sound correction or target definition compatible with the chosen critic.

Document the policy-evaluation target at every stage.

Do not accidentally train a critic to permanently prefer PF behavior when actor independence is intended.

### D1 implementation details

Implement:

- Exact fixed guidance schedule.
- Teacher action collection.
- Explicit behavior/source identity.
- Native demonstration likelihood and legal-mask checks.
- Configurable imitation steps and weights.
- Correct Adam learning-rate taper.
- Complete teacher withdrawal.
- No stale PF imitation after the autonomous phase.
- Separate logging for critic, imitation and native actor-improvement updates.
- Checkpointed curriculum state and RNG.

Avoid importing Architecture S's full training system.

Only reuse common infrastructure when its mathematical contract is actually shared.

---

# 7. Architecture-specific PF guidance

## R — PF demonstrations of parallel allocation

Construct legal PF demonstrations in R's exact native 8-stage × 18-RBG action format.

Ensure that:

- STOP labels correspond to legitimate termination.
- Forced padding is excluded from genuine imitation loss.
- Teacher traces reconstruct the intended physical allocation.
- The native greedy actor is evaluated separately from sampled behavior.
- Cross-stage STOP gradients are monitored.

Do not assume Architecture S's specific STOP repair belongs in R.

If R shows cross-stage teacher interference, demonstrate that from R's own gradients and source.

## W — PF complete-group demonstrations

Transform valid PF allocations into exact whole-group labels.

A group is an unordered UE set, not an insertion sequence.

Validate:

- Correct UE identity mapping.
- Legal group membership.
- Exact categorical group index.
- Correct rank/stream constraints.
- Proper handling of empty groups.
- Correct 1,013-group masks.

W has a particularly important failure mode:

The empty group may be the single most probable category despite substantial combined probability on nonempty groups.

Do not repair this by comparing the empty group against all nonempty probabilities only at inference, or by forcing a nonempty action.

Investigate whether PF demonstration learning, correct V-MPO weighting, policy calibration or the existing group-size prior changes the actual learned ranking.

A useful policy must still select empty groups when transmission would genuinely harm QoS.

## T — PF shortlist and downstream demonstrations

T's teacher must produce:

1. A valid unordered selected subset of the required cardinality.
2. A corresponding legal downstream allocation trace.

Preserve the exact joint policy factorization.

Use actual PF-selected sets as optional initial demonstrations, but explicitly track the difference between:

- Teacher shortlist quality.
- Learned shortlist quality.
- Downstream allocator quality.

Once PF influence is removed, T must retain the ability to choose previously ignored but deadline-critical, underserved, or spatially compatible users.

If the initial pilot does not contain more eligible UEs than the shortlist capacity, the shortlist learner cannot be meaningfully evaluated.

Design a separate genuine full-pool scenario to exercise T's defining candidate-selection advantage.

Do not claim T's selector learned a better shortlist merely because downstream allocations improved.

---

# 8. D2-RWT — Improved long-horizon packet-credit learning

We selected four-TTI Retrace for Architecture S because S uses an off-policy twin action-value critic.

**R, W and T do not use the same critic or actor-learning algorithm.**

For these architectures, preserve the established PPO/V-MPO framework unless the source audit demonstrates an actual need for a change.

The frozen Phase IV design specifies:

- Physical discount γ = 1.
- Physical GAE λ = 0.95.
- No physical-time progression between internal construction decisions.
- Original packet-completion reward.
- Causal ACK/NACK publication.
- Proper terminal bootstrap.

### First, verify GAE

GAE already incorporates future outcomes.

Determine whether the existing GAE implementation correctly propagates delayed packet-completion credit across physical TTIs.

For a transmission at TTI t with ACK publication later, the critic/advantage calculation must be able to account for that reward without incorrectly attributing it to a spatial subdecision that advances no physical time.

Audit:

- TD residual construction.
- Physical and internal discount factors.
- Advantage recursion.
- Return-to-go targets.
- Frozen old-critic snapshots.
- Terminal and nonterminal truncation.
- Delayed HARQ closure.
- Unfinished originals at rollout boundaries.
- All 44 reward/cost components per cell.

### Then test whether improvement is necessary

Use controlled finite-chain and real-trajectory examples.

Compare:

- Existing GAE/critic target.
- Exact Monte Carlo return on a finite known episode.
- A mathematically compatible bounded multistep value target if useful.
- Longer λ-return propagation where appropriate.

Do not automatically install four-step Retrace.

A four-step truncation may provide less useful long-range credit than a correct longer GAE trajectory.

Also, four physical TTIs do not necessarily cover every delayed packet outcome in a longer multi-grant sequence.

### If GAE is correct

Preserve it.

Focus on measurable critic weaknesses such as:

- Inadequate return-target scaling.
- Value initialization.
- Poor reward-versus-cost balance.
- Excessive target variance.
- Incorrect critic reuse across cohorts.
- Undertraining.
- Incorrect actor-critic gradient coupling.
- Missing terminal handling.
- Lack of useful action discrimination.

Implement only source-supported improvements.

### If GAE is incorrect or insufficient

Implement an architecture-compatible repair.

The repaired method must preserve:

- Actual physical reward timing.
- Correct on-policy actor-update semantics.
- Original physical discount.
- Independent cost components.
- Accurate finite-episode boundaries.
- Exact PPO/V-MPO action likelihoods.
- No future information in deployed observations.

If you propose explicit n-step targets, derive their equations and demonstrate how they interact with the existing GAE estimator rather than stacking two unrelated estimators.

Never claim a critic understands long-term consequences merely because its loss decreases.

---

# 9. Architecture-specific critic and actor acceptance

## R — Prefix PPO

Verify the complete 18-RBG joint action semantics at each construction stage.

Audit:

- Stage log probabilities.
- Joint PPO ratio and clipping.
- Full-prefix critic observations.
- Scalarized component advantages.
- Critic/value-target scaling.
- Genuine versus forced actions.
- Stage-0 and later-stage STOP behavior.
- Whether accepted PPO updates improve native decisions.

A key historical concern is that R's stochastic action traces changed while greedy actions remained largely invariant.

Test whether the new training improves the probability ranking of physically useful actions rather than only changing parameters.

## W — On-policy V-MPO

Audit:

- Elite advantage selection.
- Advantage scaling.
- E-step temperature.
- Weighted action likelihood.
- KL constraint.
- Group-size prior.
- Critic value targets.
- Actual physical reward ranking.
- Empty-group logit margin.
- Sampled versus greedy group choice.
- Greedy group-size distribution.

The investigation must explain whether W's major bottleneck is:

- Critic learning.
- Exploration.
- V-MPO policy improvement.
- Class/category probability fragmentation.
- Group-size prior.
- Or another demonstrated issue.

PF warm-start is not considered successful unless the learned native policy makes physically more useful whole-group choices.

## T — Joint hierarchical PPO

Audit both learning components:

- Exact subset-selection probability and gradient.
- Downstream allocation probability and PPO update.
- Selector-specific value baseline.
- Downstream prefix-value baseline.
- Shared encoder gradients.
- Proper critic conditioning before each decision.
- All-pool QoS costs.
- Correct credit assignment to the subset choice.
- Correct credit assignment to later allocation stages.

Explicitly test whether a successful packet completion can improve the selector's preference for the subset that made it possible.

Do not treat all selected UEs as equally responsible for the return.

Do not use PF shortlist imitation as a substitute for physical shortlist learning.

---

# 10. Shared simulator invariants

All three upgraded architectures must preserve the real simulator.

Critical contracts:

1. All 21 cells are represented correctly in network-level state and costs.
2. All 40 admitted UE positions retain their original demand/constraint identity.
3. Exactly 43 signed QoS cost components per cell remain intact.
4. Service prices are frozen during ordinary training rollouts and updated only under the established evaluation protocol.
5. Original-packet identity is preserved through packing, transmission, ACK and deadline closure.
6. No partial-byte success bonus is added.
7. HARQ duplicates cannot generate repeated original-packet credit.
8. True physical channel information is not leaked into actor or critic public histories.
9. Spatial construction decisions do not advance physical time.
10. Legal rank, group, subset and stream limits are preserved.
11. PF teacher actions pass through the same physical bridge and ledger as neural actions.
12. The source's corrected physical RNG and checkpoint-provenance contracts remain intact.

Do not improve learning metrics by weakening physical fidelity.

The established long-cohort design includes 4,096 packet injection TTIs plus 528 drain TTIs.

Small pilot cohorts are acceptable for engineering verification, but they cannot silently redefine the meaning of a full scientific cohort or incorrectly mark artificial rollout truncation as a true terminal state.

---

# 11. Controlled experiment design

Deliver matched baseline-versus-improved comparisons.

For each architecture:

**Baseline:** original learner, untouched scientific behavior.

**Improved:** the verified architecture-compatible PF bootstrapping and temporal-credit/training repair.

Thus create independently configurable comparisons:

- R-baseline versus R-improved.
- W-baseline versus W-improved.
- T-baseline versus T-improved.

Preserve the same simulator, reward, traffic, mobility, physical seeds and evaluation protocol within each comparison.

If changes are substantial, additionally provide optional D1-only and temporal-credit-only configurations for a later causal ablation, without automatically launching extra GPU campaigns.

### Important issue: factorial identification

When PF guidance and critic training are both changed, a baseline-versus-combined comparison does not identify which change caused a performance difference.

Document this limitation.

Use cheap CPU or bounded GPU ablations to isolate individual mechanisms when feasible.

Do not attribute all observed gains to PF or all gains to long-horizon credit without supporting experiments.

---

# 12. CPU acceptance requirements

Implement executable tests and run them in the available environment.

### PF guidance

Test:

- Correct teacher-trace conversion for R.
- Correct whole-group label conversion for W.
- Correct exact subset/allocator conversion for T.
- Legal masks and stable UE identity.
- Genuine versus forced STOP handling.
- No teacher-forged actor log probabilities.
- Correct separation of imitation and PPO/V-MPO data.
- Exact guidance schedule and teacher withdrawal.
- Correct imitation learning-rate taper.
- Full checkpointed schedule restoration.

### Temporal returns

Test:

- One physical clock.
- Exact delayed reward propagation.
- γ = 1 at physical boundaries.
- GAE λ = 0.95 where preserved.
- Correct no-discount internal construction stages.
- Correct packet/HARQ terminal handling.
- No fabricated bootstrap at true termination.
- Correct bootstrap at a nonterminal rollout truncation.
- Component-level reward/cost consistency.
- Correct actor/critic gradient boundaries.

Use synthetic finite-chain examples only for unit mathematics, not as substitutes for physical training evidence.

### R-specific tests

Test exact categorical replay, prefix PPO ratios, accepted actor-update direction and legitimate STOP behavior.

### W-specific tests

Test all supported group cardinalities, exact categorical masks, empty-group probability, group-size priors, V-MPO weighting, temperature and full KL.

### T-specific tests

Test exact unordered subset normalization, subset log probability, gradient identities, full-pool indexing, downstream PPO likelihood and joint hierarchical credit.

### Reproducibility tests

For each architecture:

- Exact policy-action replay.
- Exact optimizer serialization.
- Deterministic supported-boundary checkpoint resume.
- Uninterrupted versus resumed next-cohort equivalence.
- Source/config/runtime validation.
- No accidental checkpoint overwrites.

Run existing relevant source tests as well.

Do not claim earlier CPU test counts were rerun unless they actually were.

---

# 13. CHPC GPU acceptance and Slurm deliverables

Produce three improved-architecture pilot workflows and three reference configurations.

Expected files may include:

- `configs/r_pf_temporal_pilot.json`
- `configs/w_pf_temporal_pilot.json`
- `configs/t_pf_temporal_pilot.json`
- `scripts/run_r_pf_temporal_pilot.slurm`
- `scripts/run_w_pf_temporal_pilot.slurm`
- `scripts/run_t_pf_temporal_pilot.slurm`
- `scripts/submit_rwt_pilots.sh`
- `scripts/evaluate_rwt_pilots.py`
- `scripts/compare_rwt_pilots.py`

Use existing project conventions when they are more appropriate, but make the workflows independently executable.

Do not invent Slurm accounts, partitions or node availability.

### GPU environment

- Use an allocated CHPC GPU and `cuda:0` when practical.
- Preserve the `oran_scheduler` Conda environment where compatible.
- Each architecture runs in its own process and independent physical simulator.
- Separate checkpoints, RNG, metrics and output directories.
- No shared live simulator.
- No cross-run model checkpoint writes.

### Suggested bounded acceptance pilot

Start with a short real-Sionna CUDA smoke that validates forward passes, gradients, physical feedback, native probabilities and checkpoint resume.

Then provide a configurable pilot targeting approximately **64–80 main training physical TTIs per architecture**, using complete safe physical episodes with correct drain closure.

Additional counterfactual, evaluation and baseline simulation work must be counted separately.

This is an engineering pilot, not evidence of convergence.

Where an architecture requires more experience for its value critic or PF curriculum, report that the pilot is insufficient rather than fabricating a learning-success verdict.

For short pilots, choose and document a rounded schedule that exercises warm-start, taper and autonomous phases, without pretending a five-cohort example is equivalent to the full 10%/20%/70% curriculum.

### Do not automatically submit jobs

Prepare complete Slurm scripts, safe dry-run commands and exact launch instructions.

Only run local CPU tests and GPU tests actually accessible to your environment.

Do not claim to have executed CHPC jobs without the corresponding real logs.

Do not launch full 21-active-cell/4624-TTI campaigns.

---

# 14. Physical evaluation metrics

For all three architectures, report:

- Initial and trained native greedy delivery.
- Initial and trained sampled delivery.
- Timely ORIGINAL packets and bytes.
- Original packet failure and deadline expiry.
- First-attempt ACK/NACK success.
- HARQ retransmission outcomes.
- Actual physical transport-block delivery.
- RBG utilization.
- MU-MIMO group-depth distribution.
- Empty RBG fraction.
- UE-service deficits.
- All class-specific QoS costs.
- Critic prediction and return-target errors.
- Advantage distributions.
- Actor update acceptance and rejected-update reasons.
- Greedy action changes after training.
- Correct evaluation denominators.

Also report architecture-specific metrics.

### R

Stage-specific STOP frequency, native action distribution, prefix advantage alignment and PPO update direction.

### W

Empty-versus-best-nonempty group logit margin, group cardinality distribution, V-MPO elite effective sample size, and whether larger groups actually improve delivery.

### T

PF shortlist versus learned shortlist overlap, selection of underserved/excluded users, subset log likelihood, downstream allocator quality and physically measured effect of shortlist changes.

### Classical references

Evaluate matched:

- SU-PF.
- Existing MU-PF.
- Other current validated classical scheduling controls when available.

Do not compare new trained results against old historical PF results from different simulator versions.

Do not assume nonzero allocations imply physical learning.

---

# 15. Scientific acceptance standards

Separate the outcomes into four categories.

## A. Implementation correctness

Can the model run real Sionna, execute legal actions, update correctly and resume reproducibly?

## B. Training mechanics

Do imitation, critic and PPO/V-MPO updates execute with mathematically correct probabilities, targets and optimizer behavior?

## C. Policy learning

Does the trained policy change its native decisions in response to meaningful physical feedback, without collapsing to STOP or harmful maximum-depth scheduling?

## D. Generalization and network benefit

Does the trained policy improve original-packet delivery and QoS on independently held-out physical scenarios?

A short pilot can establish A and much of B.

It can provide preliminary evidence for C.

**It cannot conclusively establish D.**

Do not declare that an architecture works solely because optimizer parameters changed or critic loss decreased.

Do not treat W's avoidance of empty-group argmax as proof of useful MU-MIMO learning.

Do not treat T's imitation of PF shortlists as proof that its selector discovered a better admission policy.

Do not treat R's nonzero sampled service as evidence that PPO improved greedy scheduling.

---

# 16. Mandatory source preservation and collaboration safety

A separate Claude agent is implementing Architecture S D1+D2+D3a/D3b.

Your work must not interfere.

Requirements:

- Work only in a dedicated R/W/T branch or extracted source package.
- Preserve the original simulator as a common audited dependency.
- Do not overwrite Claude's modified S code.
- Do not apply speculative fixes to X/P.
- Do not merge branches automatically.
- Keep original R/W/T versions available.
- Record all source hashes and changed files.
- Provide a clear future merge/integration procedure.
- Fail closed on unexpected source-version mismatches.
- Maintain independent experiment and checkpoint namespaces.

If a shared infrastructure change is necessary, minimize its surface area and demonstrate no regressions for existing architectures.

Do not assume a future merged version has passed source or simulator acceptance merely because the isolated branch passed.

---

# 17. Deliverables

Provide a complete, independently inspectable release, for example:

`ORAN_PhaseIV_RWT_PF_Temporal_Upgrade_CHPC.zip`

It must include:

1. Complete integrated source changes for R, W and T.
2. Source-level audit report with exact file/function references.
3. Explicit D1 adaptation for each architecture.
4. Verified temporal-credit treatment for each critic.
5. Correct PPO/V-MPO training integration.
6. CPU unit and regression tests.
7. Recorded actual test results.
8. Three independent CHPC Slurm pilot scripts.
9. Original and improved configurations.
10. GPU acceptance commands.
11. Evaluation and comparison tools.
12. Deterministic checkpoint/resume contracts.
13. Source manifest and SHA256 hashes.
14. Exact deployment and test instructions.
15. A per-architecture list of unresolved scientific limitations.

Do not deliver a collection of toy prototypes without integration.

Do not deliver only recommendations when the requested implementation is feasible.

Do not declare a test passed unless you actually executed it.

If part of the work cannot be tested without CHPC, complete the source and CPU tests and label the GPU acceptance as pending.

---

# 18. Final report structure

When finished, answer in this order:

**1. Source audit:** What was wrong, what was correct and what remained uncertain in R/W/T?

**2. PF guidance:** Exactly how D1 was adapted to R, W and T without violating PPO/V-MPO.

**3. Long-horizon learning:** Whether existing GAE was correct; what you changed, if anything, and why.

**4. Architecture R:** Implementation, tests, actor/critic diagnostics, and remaining risks.

**5. Architecture W:** Implementation, especially empty-group greedy behavior and actual group-value learning.

**6. Architecture T:** Implementation, especially subset learning and preservation of PF independence.

**7. Testing evidence:** Exact commands, passed/failed/skipped counts and test output locations.

**8. CHPC deliverables:** Exact filenames, commands, expected workload, GPU requirements and runtime assumptions.

**9. Reproducibility:** Source fingerprints, checkpoint contracts, and tested resume behavior.

**10. Final artifacts:** Full downloadable source ZIP, manifest, report and instructions.

**11. Next action:** Give me the exact commands to run the first bounded CHPC pilot for each architecture.

---

# 19. Non-negotiable final instruction

This assignment is about turning three historically promising architectures into more reliable physical-learning systems.

**Preserve their scientific identities:**

- R remains relational prefix PPO.
- W remains complete-group on-policy V-MPO.
- T remains exact-subset hierarchical PPO.

Use PF as a possible early teacher, not as permanent supervision or an oracle.

Use the real delayed physical packet reward, not synthetic partial completion.

Ensure the critics learn from future consequences, but do not blindly replace mathematically correct GAE with S's four-TTI Retrace.

Never hide the STOP/empty-group problem by forcing transmissions.

Never hide the effect of an altered optimizer or critic by changing several undocumented variables.

Do the source-grounded implementation, run all available tests, and produce complete CHPC-ready pilot workflows.

**I expect an engineering deliverable that lets me objectively compare original versus improved R, W and T on real physical simulations, and determine whether PF bootstrapping and temporal-credit improvements genuinely help rather than merely make training look active.**