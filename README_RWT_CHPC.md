# Isolated R/W/T PF and temporal-value engineering release

This release implements the attached **R/W/T** assignment. R remains prefix PPO, W remains whole-group on-policy V-MPO, T remains exact-subset hierarchical PPO. It does not replace the separate S project. Original S/X/P, original actors/learners, all PHY and packet/HARQ/objective files are preserved. Read `rwt_release/SOURCE_AUDIT.md` and `rwt_release/VALIDATION.md` before interpreting results.

**Status:** integrated bounded pilot workflow. CPU/real-Sionna CPU evidence is included. CUDA and CHPC acceptance remain pending. No job was submitted; no held-out learning or generalization claim is made. The full-scale gate remains closed.

## Install in a new directory

Upload `ORAN_PhaseIV_RWT_PF_Temporal_Upgrade_CHPC.zip` to your CHPC home directory. Run in a remote CHPC terminal:

```bash
cd "$HOME"
test ! -e ORAN_PhaseIV_RWT_PF_Temporal_Upgrade
unzip ORAN_PhaseIV_RWT_PF_Temporal_Upgrade_CHPC.zip
export ORAN_RWT_SOURCE="$HOME/ORAN_PhaseIV_RWT_PF_Temporal_Upgrade"
export ORAN_RWT_RUN_ROOT="$HOME/oran-rwt-pilot-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$ORAN_RWT_RUN_ROOT"
cd "$ORAN_RWT_SOURCE"
python scripts/verify_rwt_release.py
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$ORAN_RWT_SOURCE/src:$ORAN_RWT_SOURCE/tests/rl:$ORAN_RWT_SOURCE/tests/portfolio:$ORAN_RWT_SOURCE/tests/simulator:$ORAN_RWT_SOURCE/scripts"
```

Use the existing compatible environment. Do not run `pip install -e .` into a different checkout or change packages between save and resume. Scripts import this release's `src` explicitly. `verify_rwt_release.py` checks the complete manifest and executable-source fingerprint. Existing `SOURCE_SHA256` is deliberately retained as the original export identity; **`RWT_SOURCE_SHA256` identifies this release**.

## Preflight and device acceptance

Pure CPU checks may run in an appropriate interactive CPU allocation:

```bash
bash scripts/test_rwt_cpu.sh
for a in r w t; do
  python scripts/run_rwt_pilot.py --config "configs/rwt/pilots/${a}_pf_temporal_pilot.json" --output "$ORAN_RWT_RUN_ROOT/preflight-$a" --device cpu --preflight > "$ORAN_RWT_RUN_ROOT/preflight-$a.json"
done
```

On an **already allocated** CHPC GPU, run these bounded acceptance checks. This document does not invent an account or partition. The first command checks the actual device; each smoke uses the real Sionna PHY, seven physical TTIs, and a native update. T uses 12 UEs. No mock PHY is substituted.

```bash
python -c 'import torch,sionna; print(torch.__version__,sionna.__version__); print(torch.cuda.get_device_name(0))'
python -m pytest tests/rwt/test_cuda.py -q -rs
for a in r w t; do
  python scripts/run_rwt_pilot.py --config "configs/rwt/pilots/${a}_pf_temporal_pilot.json" --output "$ORAN_RWT_RUN_ROOT/gpu-preflight-$a" --device cuda:0 --preflight > "$ORAN_RWT_RUN_ROOT/gpu-preflight-$a.json"
  python scripts/check_rwt_resume.py --config "configs/rwt/smoke/${a}_resume_smoke.json" --output "$ORAN_RWT_RUN_ROOT/resume-smoke-$a" --device cuda:0
done
```

The resume check executes direct two cohorts, split one cohort, then resumes the next cohort in another process. Each architecture's small fixture uses **28 extra main TTIs plus 28 extra teacher TTIs**, not the 80-TTI pilot budget. Exact learner/optimizer state, actor/critic initialization, RNG, prices, reports and curriculum must match. CPU evidence does not establish cross-device or CHPC equivalence.

Optional explicit teacher-device smoke (also seven TTIs per architecture):

```bash
for a in R W T; do
  python scripts/smoke_rwt_physical.py --architecture "$a" --device cuda:0 --teacher MU-PF --update --output "$ORAN_RWT_RUN_ROOT/teacher-smoke-$a.json"
done
```

## Launch independent bounded pilots after reviewing preflight

Each supplied job requests **one GPU, four CPUs, 80 GB RAM, maximum two hours**. The runner's soft budget is 6,600 seconds with at least a 300-second checkpoint margin plus 1.5 times the longest observed cohort duration. Slurm sends a warning 600 seconds before allocation expiry. `exec` makes Python receive it. Completed cohort checkpoints survive a later kill; an interrupted uncommitted cohort must be re-executed. There is no assertion that an unmeasured first cohort is guaranteed to finish before the wall limit.

Use your existing valid Slurm account/partition configuration, or set `SBATCH_ACCOUNT` and `SBATCH_PARTITION` to values already authorized for your project. They are intentionally absent from these scripts.

```bash
bash scripts/submit_rwt_pilots.sh
sbatch scripts/run_r_pf_temporal_pilot.slurm
sbatch scripts/run_w_pf_temporal_pilot.slurm
sbatch scripts/run_t_pf_temporal_pilot.slurm
```

The helper without arguments only prints commands. `bash scripts/submit_rwt_pilots.sh --submit` is an alternative explicit user-initiated submission of those same three jobs. Do not run both forms.

Matched original references:

```bash
sbatch scripts/run_r_baseline_pilot.slurm
sbatch scripts/run_w_baseline_pilot.slurm
sbatch scripts/run_t_baseline_pilot.slurm
```

Each process owns its own simulator, RNG, optimizers, output directory and checkpoint stream. Job-specific directories prevent accidental overwrites.

### Workload and controls

All default arms use two active cells, 12 admitted UEs per cell, 18 PRBs/18 RBGs, imperfect delayed reports, and all 21 cells / 40 identity slots in the objective. Each finite cohort is 6 injection + 8 maximum deadline + 2 ACK-drain TTIs = 16 TTIs. Five actor cohorts give **80 main physical TTIs**, at most 20 native actor epochs. Combined/D1 arms add **80 teacher TTIs** and 20 CE updates. The rounded phases are warm/taper/autonomous/autonomous/autonomous; the realized teacher fractions are .8/.5/0/0/0. This is an engineering pilot, not convergence training.

Available files under `configs/rwt/pilots/`, for each prefix `r`, `w`, `t`:

| Suffix | PF demonstrations | Value changes | Teacher MC initialization | Physical lambda |
|---|---:|---:|---:|---:|
| `baseline_pilot.json` | no | no | no | .95 |
| `d1_only_pilot.json` | yes | no | no | .95 |
| `d2_only_pilot.json` | no | yes | no | .95 |
| `pf_temporal_pilot.json` | yes | yes | yes | .95 |
| `pf_temporal_no_teacher_value_pilot.json` | yes | yes | no | .95 |
| `pf_mc_control_pilot.json` | yes | yes | no | 1.0 |

The three primary Slurm files select `pf_temporal`; reference files select `baseline`. For an ablation use the same runner in an allocated GPU, for example:

```bash
python scripts/run_rwt_pilot.py --config configs/rwt/pilots/r_d1_only_pilot.json --output "$ORAN_RWT_RUN_ROOT/r-d1-only" --device cuda:0
```

No manual Python file or source edit is needed. Config validation rejects >80 main TTIs, >5 cohorts, >16-TTI episodes, >3 active cells, >16 users, 273-PRB training, excessive teacher budget, or T pools <=10. It is not a route around the original full-scale authorization gate.

## Monitoring, checkpoint and exact resume

`cohort_NNN.pt` is immutable and atomically written after a closed cohort; `cohort_000.pt` is initialization. `latest.json` points to the latest complete checkpoint. `cohort_000.json` describes the first collected cohort. Machine-readable teacher/cohort files contain all original costs, packet accounting, actions, public ACK/NACK, per-grant predicted/realized SINR, likelihood and value diagnostics. `results.json` and `morning_report.md` are generated when the invocation ends normally or responds to the soft stop.

For the R improved job, after submission:

```bash
R_RUN=$(find "$ORAN_RWT_RUN_ROOT" -maxdepth 1 -type d -name 'r_pf_temporal-*' | sort | tail -1)
python scripts/monitor_rwt_pilot.py "$R_RUN"
```

Resume a known latest complete R checkpoint in a new job/output namespace:

```bash
export ORAN_RWT_RESUME=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$R_RUN/latest.json")
sbatch scripts/run_r_pf_temporal_pilot.slurm
unset ORAN_RWT_RESUME
```

Replace the R directory prefix and Slurm filename with W or T for those architectures. If killed before cohort 1, set `ORAN_RWT_RESUME="$R_RUN/cohort_000.pt"` explicitly. To resume without Slurm inside an existing GPU allocation:

```bash
python scripts/run_rwt_pilot.py --config configs/rwt/pilots/r_pf_temporal_pilot.json --resume "$R_RUN/cohort_001.pt" --output "$ORAN_RWT_RUN_ROOT/r-resumed-$(date -u +%Y%m%dT%H%M%SZ)" --device cuda:0
```

Resume requires the exact source, full config, PyTorch/build/package inventory, numerical settings, visible GPU properties and device string. Changed configurations or CPU-to-CUDA loads intentionally fail. Save/resume preserves actor, value network, native Adam state, V-MPO eta/alpha optimizers, imitation Adam state and learning rate, curriculum, initial actor/value snapshots, price identity and Python/NumPy/Torch/Sionna RNG. No historical checkpoint is edited or rebranded. The old S package-inventory recovery exception is not applied to this new RWT schema.

## Matched physical evaluation

The evaluation is a separate allocation so it cannot consume training's checkpoint margin. Configured diagnostic seeds are `28111907` and `28112916`; training/teacher seeds use separate event-key namespaces. Seed 28111907 was examined here only with the tiny R smoke protocol; the result and lack of greedy improvement are recorded in VALIDATION.md, and no setting was tuned in response. These are pilot diagnostic holdouts, not a license to tune repeatedly and then claim independent generalization. Freeze settings before CHPC evaluation and use a new untouched suite for a later generalization claim.

Policies: initial/trained native categorical greedy, initial/trained sampled, common SU-PF and MU-PF. T additionally evaluates the trained allocator with a PF shortlist. W explicitly removes its existing collection prior for *both* initial and trained deployment controls. No forced nonempty or grouped probability decoder is used.

For R (substitute W/T exact config and checkpoint paths):

```bash
export ORAN_RWT_CONFIG="$ORAN_RWT_SOURCE/configs/rwt/pilots/r_pf_temporal_pilot.json"
export ORAN_RWT_CHECKPOINT="$R_RUN/cohort_005.pt"
sbatch scripts/run_rwt_evaluation.slurm
```

One-seed option inside an existing GPU allocation:

```bash
python scripts/evaluate_rwt_pilots.py --config "$ORAN_RWT_CONFIG" --resume "$ORAN_RWT_CHECKPOINT" --output "$ORAN_RWT_RUN_ROOT/r-eval-one" --device cuda:0 --one-seed
```

Full two-seed evaluation costs 192 additional physical TTIs for R/W and 224 for T; one seed halves that. It records initial/trained per-component empirical MC error. Greedy and forced-PF-shortlist MC are deployment-policy diagnostics; a sampled-policy value network is not claimed to estimate a different policy's exact value. Evaluation preserves checkpoint RNG and never fits on the holdouts.

Evaluate the baseline checkpoint under its exact baseline config separately, then compare:

```bash
python scripts/compare_rwt_pilots.py --baseline "$ORAN_RWT_RUN_ROOT/r-baseline-eval/evaluation/summary.json" --improved "$ORAN_RWT_RUN_ROOT/r-improved-eval/evaluation/summary.json" --output "$ORAN_RWT_RUN_ROOT/r-comparison.json"
```

Here `r-baseline-eval` and `r-improved-eval` are example output names you pass to the evaluation runner. The comparison rejects source, environment protocol, seed, policy-row and offered-demand mismatches. Repeat for W/T. For causal D1/D2 interpretation, compare the ablation arms too. No single loss decrease, parameter change, increased MU depth or nonzero service is automatically labelled learning.

## Artifact and metric map

- `rwt_release/SOURCE_AUDIT.md`: all 15 source-audit questions, D1/D2 mathematics, hypotheses and limitations.
- `rwt_release/VALIDATION.md`, `rwt_release/evidence/`: actual local commands, outputs, failures and device limitations.
- `rwt_release/original_files.json`, `changed_files.json`, `source_origin.json`: preservation and provenance.
- `SHA256SUMS`: SHA256 of every packaged file except itself.
- `RWT_SOURCE_SHA256`: executable-source fingerprint using the unchanged common algorithm.
- `scripts/verify_rwt_release.py`: verify before use.

Per-cohort metrics retain all 43 signed costs for each of 21 cells, actual original-packet ledger rows, deadline failures, public first/retry ACK/NACK, confirmed ranges, attempted payload, TB counts, occupancy/depth and excluded UE service. Closed-ledger totals cross-check feedback counts, including closure, and require no pending HARQ/unresolved originals. The Sionna PHY, its predicted-versus-realized SINR limitation and the legacy SU-PF nine-band cap are unchanged and documented. No full 40-UE/21-active-cell training acceptance is claimed.

The `fixed_history_greedy_decisions_changed` aggregate counts changed probe rows (one parallel stage vector, whole-group vector or selected subset), not the number of individual RBG entries. Full before/after arrays are retained in each cohort JSON for exact per-head comparisons.

Keep the documented `PYTHONPATH` export and supplied CLI startup identical for training, evaluation and resume. The inherited strict inventory hash includes distribution discovery; ad-hoc import-path changes can enumerate source egg-info a different number of times and are rejected. This release does not waive inventory checks or migrate old checkpoint provenance.
