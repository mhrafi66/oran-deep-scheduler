## Current reproducibility repair

The November 11 repair and validation commands are in [REPRODUCIBILITY_REPAIR.md](REPRODUCIBILITY_REPAIR.md). The current [architecture evidence tracker](docs/REPRO_TRACKER.md) supersedes the historical status below.

# Phase IV engineering handoff · 10 November 2026

**Disposition: implementation candidate for bounded CHPC validation. Full-scale training is NOT AUTHORIZED.** The earlier independent BLOCKED disposition remains in force. This package contains one complete working tree based on the supplied integrated v2. Its original archive, previous audit, historical raw evidence, specification, and handoff are preserved under the outer evidence directory.

## Install and verify

Place the delivered ZIP in your home directory on CHPC. These commands create a fresh checkout. The supplied v2 checkout and the canonical research tree remain available for historical replay.

```bash
set -euo pipefail
DEST="$HOME/oran-engineering-20261110"
test ! -e "$DEST"
mkdir "$DEST"
unzip -q "$HOME/ORAN_PhaseIV_Engineering_20261110.zip" -d "$DEST"
cd "$DEST/ORAN_PhaseIV_Engineering_20261110/oran-phase4-integrated"
python3 scripts/verify_engineering_tree.py --baseline-zip ../evidence/inputs/integrated-v2.zip
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
python scripts/run_phase4_integrated.py --config configs/temporal/T.json --preflight
```

The PYTHONPATH setup directly imports this checkout. It avoids changing the editable package registration used by the older worktree. The manifest lists every source file and its before/after SHA-256 for changed paths. Verification also checks the preserved inputs and evidence. Run it immediately after extraction.

## Ordered CHPC checks

Run the following from the engineering checkout inside a fresh GPU allocation. Obtain one from Notchpeak with the first command, then re-enter the checkout and activate the same Conda environment if your interactive shell starts elsewhere.

```bash
salloc --account=soc-gpu-np --partition=soc-gpu-np --nodes=1 --gres=gpu:1 --cpus-per-task=4 --mem=128G --time=04:00:00
cd "$HOME/oran-engineering-20261110/ORAN_PhaseIV_Engineering_20261110/oran-phase4-integrated"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export ORAN_WORKTREE="$PWD"
export ORAN_RUN_ROOT="$HOME/oran-engineering-evidence-$(date -u +%Y%m%dT%H%M%SZ)"
srun --ntasks=1 bash scripts/validate_phase4_temporal.sh "$ORAN_RUN_ROOT" all
```

The ordered command checks CPU and neural regressions, short physical cases, dense-versus-streamed Sionna evidence, a 21-active-cell case, a 273-PRB/40-UE case, then T, R, S, W, X and P. Each arm uses separate processes, simulator instances, actors, optimizers, checkpoints and output paths. It stops at the first failing command. Slurm wall time is a cap. The P physical search in particular may exceed it. On a failed gate, inspect the run log and per-arm artifacts before deciding whether to run a separate diagnostic. No full-scale submission occurs.

Select `shared` or an architecture in place of `all` with a fresh output directory to isolate a failure. Six standalone bounded job templates are in `scripts/slurm/temporal`. Example in an activated shell with the variables above:

```bash
sbatch --export=ALL scripts/slurm/temporal/T.slurm
```

An individual template runs the selected architecture's bounded sequence and CPU regressions. Run the shared physical suite once for the same source and environment. The ordered script records package freeze, explicit Conda specification, GPU details, continuous/resume comparison, training checks, matched evaluation and each failing command. Performance superiority is not an acceptance criterion. The inherited zero-service gate still exits 2, after writing evaluation evidence. If the script stops early, later arms have no execution result.

### Exact continuous/resume commands

In an allocated GPU shell with the environment above, the T sequence can be reproduced independently. Use a new directory. The absolute cohort count is the target in both commands for the split run.

```bash
D="$HOME/oran-t-replay-$(date -u +%Y%m%dT%H%M%SZ)"
C=configs/temporal/T.json
python -u scripts/run_phase4_integrated.py --config "$C" --run-dir "$D/continuous" --cohorts 3
python -u scripts/run_phase4_integrated.py --config "$C" --run-dir "$D/split" --cohorts 1
python -u scripts/run_phase4_integrated.py --config "$C" --run-dir "$D/split" --cohorts 3 --resume
python scripts/check_phase4_integrated_resume.py --continuous "$D/continuous/checkpoint.pt" --resumed "$D/split/checkpoint.pt"
python scripts/check_phase4_learning_acceptance.py "$D/continuous/results.json"
python scripts/evaluate_phase4_integrated.py --config "$C" --checkpoint "$D/continuous/checkpoint.pt" --out "$D/matched.json"
```

For P, run `scripts/run_phase4_p_calibration.py --config configs/temporal/P.json --out "$D/calibration.json"` with Python first, then add `--calibration "$D/calibration.json"` to its training and evaluation commands. The runner recomputes coverage and score gates and verifies source, runtime and config. The checkpoint binds the calibration file hash. `audit_phase4_p_predictions.py` reports teacher validation predictions and actual matched independent-seed realizations after candidate selection. A single held-out label state is descriptive.

## Execution path and scientific mapping

| Frozen specification | Engineering path | Implementation and evidence |
|---|---|---|
| Common physical clock, cohort closure, C1–C7; §16, §24 | `phase4_temporal_protocol.py`, `phase4_temporal_radio.py`, `temporal_collection.py` → `Phase4JointWorld.step` → `decode_coupled_frozen_plans` → whole-grant ILLA/TBLER → `Phase4TrainingWorld.step` | All 21 BSs declare a plan or silence before decoding. CFR is expanded for selected receivers and frequency chunks. Causal report-time SVD, independent measurement noise, 4-bit CQI proxy, dropout, stable physical IDs, signed original-demand costs and a single packet transition per physical TTI. PRB spans cover 18 or 273 PRBs, including the final one-PRB group. Local CPU evidence covers the protocol and ledger. GPU oracle and physical jobs are unexecuted. |
| Missing CSI; §12/16 action legality | `phase6_r_actor.py`, portfolio W/X masks, `phase6_r_phy_bridge.py`, `phase4_causal_phy.py` | Missing report validity stays visible. New data with a missing scheduled edge uses rank one and MCS 0 for the whole TB. That edge uses a predeclared normalized DFT transmit column. Existing HARQ rank, MCS and bands take precedence. All six policies share the bridge. Temporal SU-PF uses the same finalizer and a public 0.1 bits/RE missing-score prior. Padded/ineligible UEs and reserved bands remain masked. |
| Packet/HARQ, EDF, physical boundary semantics | `phase4_packet_world.py`, `phase4_edf.py`, `phase4_objective.py` | Immutable arrived feedback identifies cohort/cell/UE/transmit slot, attempt and exact original ranges. Both simulated arrivals and redelivered messages take the same commit path. An identical first or late duplicate has no second effect. A contradiction rejects the whole input batch. ACKs credit timely completion using decode time. Live per-flow indices and boundary-only offer lookup avoid rescanning all historical ledger rows in each packet view. Tests ran locally. |
| R.8–R.10 | `RRelationalActor`, `prefix_training.py`, `integrated_training.py` | Eight zero-time stages, product over 18 RBG choices inside each native stage, 21-cell prefix value with 44 components, physical GAE and trust checks. Retains the native likelihood. The temporal run and actual optimizer/resume are untested here. |
| S.8–S.17 | `s_teacher.py`, `s_training.py`, `network_models.py` | Native 16 conditional rounds, two demonstration passes, fresh-policy replay, nonlinear scalar twin Q, four next actions and sampled MPO. Replay now includes compulsory HARQ incidence both for observed actions and proposed current/next actions sent to Q. Raw reward and 43 costs remain available for relabeling. Full-scale config reserves 8,192 capacity, 4,096 warm fill, 32 worlds/32 proposals and 2,048 teacher TTIs. Bounded jobs use one demonstration cohort, 22-transition warm fill, batch 2 and 4 proposals. No executed Q-ranking calibration or full update-to-data cadence. |
| W.6–W.17 | `w_actor.py`, `w_adaptive_vmpo.py`, integrated learner/evaluator | All 1,013 groups including empty, top-half V-MPO, temperature and KL prices; full-pool value. Greedy and sampled tests retain the checkpoint prior. Group/empty probability diagnostics and original timely service are recorded. The historical greedy-empty outcome remains unresolved for the new source. |
| X.6–X.17 | `x_actor.py`, `x_bundles.py`, prefix PPO; `phase4_trace.py` | Native goal, bundle and residual actions; X nominal bytes now use each RBG's actual RE width. Only original completions enter reward. Historical failure replay and receiver-level decomposition are included. No historical X checkpoint or matched result JSON from the reported run was in the supplied ZIP. |
| P.6–P.18 | `p_scenario.py`, `p_filter.py`, `p_candidates.py`, `p_training.py`, `p_fit.py`; calibration/evidence scripts | 128 independently seeded Sionna hypotheses; likelihoods for arrived CQI, rank, subspace distance and ACK/NACK; ESS and systematic resampling. A public tape holds the gNB's own past frozen transmit plans, reported CSI, observed arrivals and matured messages. Fresh hypotheses replay the same joint decoder and ledger; unresolved decode bits are sampled. A class-shrunk per-UE Beta-Bernoulli model samples future arrivals. Root generation uses 8 student, 8 classical and 16 legal edits, records duplicates and uses canonical allocations. Eight search and eight validation scenarios score 32 roots and eight distinct finalists, with terminal truncation or frozen-value bootstrap at 16 slots. The student uses detached validation scores and replayed native traces. Four-iteration label retention and value fitting on actual trajectories are connected to the checkpointed trainer. Only likelihood, resampling, traffic estimation and calibration math were tested locally. |
| T.6–T.17 | `t_subset.py`, `temporal_collection.py`, `prefix_training.py`, acceptance checks | Shared full-pool E64 and exact fixed-cardinality subset likelihood precede the eight R stages. Matched bounded configs admit 12 UEs per active cell; first-boundary offers cover all 12. The gate demands a genuine subset, >10 observed eligible UEs, behavior-logp replay, a nonzero selector-only **policy** gradient, an accepted selector-head parameter change and retained original demand for omitted UEs. Per-UE offered, timely and signed costs are written; cumulative feedback reconciles against the independent terminal ledger. Actual physical subset training is untested. |

The Nokia paper provides the physical baseline context. The matched classical reference here is reported-CSI single-user PF. Historical Nokia MU PF-Greedy results are a different comparison.

## X forensic replay on the frozen CHPC installation

Run this against the earlier checkout whose fingerprint produced the X checkpoint, including the exact stale-test correction if present. The driver refuses a mismatched checkpoint hash, source fingerprint, runtime contract or manifest. The new engineering checkpoint loader is not used for historical weights.

```bash
V2="$HOME/oran-v2-review/ORAN_PhaseIV_Integrated_V2/oran-phase4-integrated"
: "${V2_X_CHECKPOINT:?Set this to the original three-cohort continuous/checkpoint.pt}"
: "${V2_X_MATCHED:?Set this to the corresponding original matched.json}"
TRACE="$HOME/oran-x-forensic-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/replay_v2_x_failure.py --v2-tree "$V2" --checkpoint "$V2_X_CHECKPOINT" --matched "$V2_X_MATCHED" --out "$TRACE"
python scripts/summarize_phase4_grants.py "$TRACE/events.jsonl"
```

The manifest selects the actual seed with 756 assignments and zero timely bytes. The replay checks original PF, initial greedy X and trained greedy X totals before accepting a reproduction. It logs each requested membership, linked band/group/layer, predicted/achieved SINR, MCS, TBLER, scheduled TB capacity and payload, arrived ACK/NACK attempts, ranges and final original packet record. The summary identifies the first observable loss of service. For example, linked TBs carrying original payload followed only by NACKs identify a different failure boundary from confirmed fragments that never complete before deadline. These counts alone cannot establish the cause of the historical 756/0 case.

## Engineering decisions and outstanding blockers

| Independent blocker | Current status and decisive missing evidence |
|---|---|
| A01, exact numerical runtime | **Blocked.** No local Torch/Sionna, GPU or Slurm. Neural and physical tests are written. The earlier user-run 158-pass suite belongs to v2. |
| A02, common physical scale | **Implemented path, unqualified scale.** The simulator can stream PHY without retaining training frames. Full 21×40×273×4,624 simultaneous operation, time/memory and full-cohort neural storage have not been validated. The CIR implementation shards receivers; all cells interfere through the actual frozen beams at each victim, but sharding removes cross-receiver shadow-fading correlation. Qualify it against joint UMa on small receiver sets before using this for final science. The dense CIR oracle checks absolute-time replay and RNG isolation on the installed Sionna. |
| A03, causal Expert Iteration | **Integrated, GPU-unexecuted.** The bounded run uses one label state per cohort and one state per retained iteration, terminal truncation, two CE passes, four value passes. Full 128-label/2,048-world-TTI cadence, posterior diversity, calibration and teacher ranking remain unqualified. The rank/subspace filter uses an approximate likelihood. Very low ESS can leave one surviving latent seed without rejuvenation. The measured calibration gate may fail. Physical search has a high compute cost even in the bounded case. |
| A04, missing CSI | **Source changed; CHPC required.** Check finite coupled SINR, MCS override, raw-missing-slot perturbation invariance and preserved retry metadata. Initial absence is explicit even at the first TTI. Direction information still uses noisy ideal SVD, not a bit-accurate PMI codebook. |
| A05, W behavior | **Open.** Compare greedy argmax, aggregate nonempty mass, sampled behavior and actual completed bytes on the same scenarios. No category was removed to improve greedy performance. |
| A06, T physical selection | **Source and hard gates implemented; execution pending.** Require two accepted fresh cohorts plus exact split/continuous agreement. |
| A07, sustained native learning | **Open.** Bounded updates are not final R/X/T/W minibatch cadence. S still uses a bounded number of updates per cohort, and its full update-to-data ratio and Q ranking require engineering and evidence. P's calibrated label pipeline and horizon-tail values require validation. No QoS, policy improvement or convergence conclusion follows. |
| A08, feedback identity | **CPU behavior tested.** First/duplicate/contradictory/late ACKs, replayed NACK concurrent with a later successful retry, original ranges and tail closure have executed tests. Joint GPU integration remains to run. |
| A09, reproducibility and qualification | **Partially implemented.** Cohort boundaries persist Adam, actor/critic, S replay/targets/teacher initialization, prices, RNG and P labels/alpha. Source and config, package inventory, Torch build, device and calibration hashes bind resume. Exact target-host checkpoint equality, all matched evaluations and independent review remain pending. |

**Protocol limits.** The compact workload has one configured class-dependent flow per UE, deterministic all-pool initial demand, and subsequent independent Bernoulli packet arrivals. Use the published training grid, richer traffic mixes, radio calibration, inter-cell spatial-correlation checks and production memory profiling before scientific comparisons. The per-receiver implementation trades throughput for bounded channel tensor size. It replays a fixed Sionna realization with two time samples at the requested absolute time. Small and medium cases take this same route. A full training collector still retains dense public snapshots and prefixes. Current dual-control pilot intervals exceed these three short cohorts and will not exercise every full-schedule transition.

**Local evidence.** Read the outer `evidence/local` directory for raw logs and their exact generating commands. The 4,624-boundary stress ran all 21 cell ledgers, 40 UEs/cell, three offered bursts and predetermined TB outcomes. It exercises accounting and delayed feedback, with no modem or neural optimization. The 126,000 timely and 126,000 failed bytes are deliberately prescribed by that test. Full-scale scripts terminate with status 78 without starting Python. Only a later independent exact-source/evidence review can change the release disposition.
