# Integrated Phase IV implementation and adversarial audit

**Status: development delivery; full-scale training BLOCKED.** This release adds coordinated native training infrastructure and fixes shared mathematical/accounting defects. It is not a validated six-model research result. Start with `docs/IMPLEMENTATION_TRACKER.md` and the independently written `docs/FINAL_ASTRA_AUDIT.md`.

## Source of truth and provenance

The authoritative design is `ORAN_Phase_IV_Architecture_Finalization_2026-11-03.pdf`, especially the full architecture sections, common C1–C8 equations, Section 22 critics, Section 26 simulator interfaces, Section 27 reproducibility, and Section 33 frozen build cards. The updated Nokia paper supplies the physical/baseline research context. The illustrated handbook is explanatory; it does not override the finalization document.

All 540 files of the supplied source snapshot matched its SHA256 manifest before modification. Snapshot metadata identifies canonical CHPC commit `793e8d56185b27510b1002ebb737cf7848c5d541`, branch `phase4/portfolio-v04-integrated`. This delivery does not contain or alter that remote repository's Git history. `integrated-v2.patch` is against the supplied filesystem snapshot, which also included one untracked file.

The claimed detailed master handoff was **not present** among the five supplied attachments or located in the file search. `ASTRA_HANDOFF/README.txt` is only a 366-byte snapshot notice, not the requested history/delivery contract. The existing readmes, source, three PDFs and experimental evidence were inspected instead. The missing handoff remains an explicit reconciliation item; its contents have not been invented.

The bundle preserves the three supplied PDFs, source metadata and original experimental evidence separately from new verification. Historical readmes and manifests remain for provenance; their success statements do not certify this release. Use `verification/RESULTS.json`, the current delivery manifest and final Astra report for this release's status.

## What changed

- Native R/X/T prefix PPO now uses a full 21-cell construction prefix, a frozen generating policy, physical-time GAE, one advantage scale, actual native decision ratios and normalization by physical TTIs. X can perform repeated epochs and fresh-cohort updates rather than stopping at the original one-update guard.
- S has a world replay ring, independent scalar joint-allocation Q twins and targets, four next-action samples, MPO temperature fitting, independent reference-prefix KL, projected policy KL price and Q-only refresh after service-dual changes. The bounded pilot deliberately reduces replay warm fill and candidate/batch counts; it is not the primary full-scale recipe.
- W has an equivariant full-pool observation critic, legal-group/cardinality prior schedule, complete-world exact categorical KL, ten eta steps and projected alpha ascent. Empty remains legal. This work does **not** establish recovery from the supplied greedy-empty failure.
- T shares one full-pool E64 encoding between its exact conditional-Bernoulli selector and downstream R decoder. Its physical acceptance requires real stochastic subset decisions; the current two-eligible-UE pilot cannot satisfy that requirement.
- P has explicit causal-backend interfaces, scenario separation, search/validation orchestration, clipped baseline-relative Expert Iteration weights and four-iteration label retention. Its calibrated posterior/common-PHY backend and fitted end-to-end campaign are missing. The runner refuses P rather than substituting PPO or cloning private simulator state.
- Shared changes correct transition-end feedback attribution, separate initialization accounting, merge packets across flows for EDF, use physical-event-keyed decode randomness, implement reflected debt, and repair causal observation counters. Full-pool critics retain UE identity equivariance and condition action attention on complete incidence.
- Cohort-boundary checkpoints include models, optimizers, replay/targets, duals, counters and RNG state. Resume requires matching source, config, Python/package/CUDA/cuDNN/device and deterministic settings. Held-out evaluation records checkpoint identity, exact evaluation prices and seed disjointness. Acceptance rejects rejected-only/no-op training.

## Install in an isolated directory

Extract the complete bundle; avoid overwriting your canonical worktree. In the existing CHPC `oran_scheduler` environment used for the original evidence:

```bash
unzip ORAN_PhaseIV_Integrated_V2_Audited.zip -d "$HOME/oran-v2-review"
cd "$HOME/oran-v2-review/ORAN_PhaseIV_Integrated_V2/oran-phase4-integrated"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
python scripts/run_phase4_integrated.py --config configs/acceptance/X.json --preflight
```

These commands reuse your established Sionna/Torch environment. `requirements-phase4-cpu.txt` lists minimum dependencies for core/Torch development; it is **not** a frozen, tested numerical environment or a Sionna installation lock. Do not replace an established CHPC environment from those lower bounds. Each actual run records resolved numerical dependencies in `runtime.json` and its checkpoint. Also archive `python -m pip freeze` and `conda list --explicit` with real GPU results. Source changes and old checkpoints are intentionally incompatible; do not load v0.x/v1.x weights as a v2 resume.

Alternatively, apply only the patch to a separate exact snapshot checkout:

```bash
git apply --check /absolute/path/to/ORAN_PhaseIV_Integrated_V2/integrated-v2.patch
git apply /absolute/path/to/ORAN_PhaseIV_Integrated_V2/integrated-v2.patch
```

The complete bundle remains the reference because it includes independent reports, evidence and delivery hashes.

## Tests and bounded GPU acceptance

The following core suite ran here: **29 tests passed**. It exercises actual packet/ledger/EDF/event-RNG production code, detached NumPy GAE, an independent augmented-chain telescoping oracle, 21-cell scalarization, configuration validation and adversarial acceptance gates.

```bash
PYTHONPATH=src python -m unittest discover -s tests/acceptance -p 'test_*.py' -v
python -m compileall -q src scripts tests
```

Torch/Sionna and CUDA were unavailable in the delivery environment. Installation attempts were denied by the package network endpoint. Thus **no new Torch test, model forward/backward pass, Sionna run, checkpoint equivalence, throughput improvement or W recovery is claimed**. Syntax parsing passed for 437 Python files and Bash parsing for 13 scripts; neither establishes runtime correctness.

Run the neural tests in the CHPC environment:

```bash
python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase4_round3_world.py
```

For a complete bounded acceptance sequence inside one allocated GPU, with a new output directory:

```bash
bash scripts/accept_phase4_gpu.sh X /absolute/path/to/new/X-v2-acceptance
```

The same script accepts R/S/W/T. It runs the neural suite; three continuous cohorts; one cohort plus a separate resume to three; full checkpoint comparison; accepted-update checks across at least two fresh cohorts; and matched held-out initial/trained greedy/sampled evaluation. It exits on failure. **T currently must fail selector coverage; W may fail zero-service greedy checks.** Those failures are evidence to address, not gates to disable. The script's pass would only qualify this reduced static-radio pilot, not sustained full-scale learning.

Individual commands, useful for diagnosis:

```bash
python scripts/run_phase4_integrated.py --config configs/acceptance/X.json --run-dir /absolute/new/X --cohorts 3
python scripts/run_phase4_integrated.py --config configs/acceptance/X.json --run-dir /absolute/new/X --cohorts 6 --resume
python scripts/check_phase4_learning_acceptance.py /absolute/new/X/results.json
python scripts/evaluate_phase4_integrated.py --config configs/acceptance/X.json --checkpoint /absolute/new/X/checkpoint.pt --out /absolute/new/X/matched.json
```

`--cohorts` is an absolute completed-cohort target, not an increment. Checkpoints commit only after complete packet/ACK/deadline closure. Evaluation uses declared cold-start fixed prices 0.1, not calibrated constraint prices. SU-PF in these comparisons is the existing reported-CSI SU baseline, **not** Nokia's MU PF-Greedy. Four held-out pilot scenarios do not replace the final multi-seed statistical protocol. For W an additional explicitly declared `--w-prior annealed` evaluation can distinguish residual prior effects; it must not silently replace the checkpoint-prior deployment result.

## Slurm and the full-scale block

Six independent bounded pilot scripts and six reserved full-scale scripts are under `scripts/slurm/`. They request one GPU/process per architecture; account/partition and conda path follow the supplied CHPC scripts and must match the actual allocation. An acceptance Slurm script runs only collection/training, not the entire acceptance pipeline; its job name is not a pass certificate.

Example bounded pilot submission, after the neural suite passes:

```bash
export ORAN_WORKTREE="$PWD"
export ORAN_RUN_ROOT=/absolute/path/to/new/independent-pilots
sbatch --export=ALL scripts/slurm/acceptance/X.slurm
```

P's pilot exits because its backend is absent. Every full-scale configuration first requires an independent **GPT-6 Astra PASS bound to the exact current source/test/config fingerprint**, with all required runtime evidence. The included final report is BLOCKED. A second explicit guard refuses full-scale execution because the full 21-active-cell temporal training driver is still missing. Do not submit the reserved full-scale files. They are scaffolding, not executable full-budget experiments.

## Limits and next acceptance work

Read the tracker and independent report before running new experiments. The priority is executed Torch verification and exact continuous/resume comparison; a >10-eligible-UE physical workload for T; sustained X/R/W learning under real temporal radio conditions; W greedy recovery with empty legal and matched baselines; S replay/Q ranking and primary replay schedule; P posterior calibration, P.6 proposal/duplicate semantics, nonanticipation and actual common-PHY search. Missing-CSI conservative fallback, duplicate-event ingestion, exact architecture feature details and full-scale schedules must also be closed. A new independent final Astra audit is required after those changes and evidence. No rule allows finite gradients, changed parameters or these unit tests to stand in for correct reinforcement learning.
