# Architecture X — bounded CHPC acceptance v2 (one GPU) and historical job 16852770

Nothing in this package has been run on CUDA, and no Slurm job has been submitted. Every script prints the source
fingerprint and config hashes, and writes only under the run directory you name. The only command that submits anything
is `submit_x_gpu_acceptance.sh` without `--dry-run`; run it only when you have authorized the job.

## 0. Login-node checks (no GPU, no Slurm)

```bash
cd /path/to/oran-phase4-integrated
sha256sum -c --quiet SHA256SUMS.txt && cat SOURCE_SHA256      # must print the fingerprint in x_repair2/README.md
python scripts/run_phase4_integrated.py --config configs/temporal/X_credit.json --preflight
bash chpc_x/submit_x_gpu_acceptance.sh --dry-run           # prints the exact sbatch line; submits nothing
```

## 1. Historical CUDA job 16852770 (read-only; login node, then a few GPU minutes)

```bash
bash chpc_x/collect_x_history.sh ~/oran-sx-review-20261111/corrected-X-20261112T013357Z ~/x-history-16852770.tgz
tar xzf ~/x-history-16852770.tgz -C ~                       # -> ~/x-history/...
ls ~/x-history/candidate-steps | head                      # per-update actor files; none -> the crossing cannot be located
# on a GPU node you are already allowed to use (salloc/srun is a Slurm job: only with your authorization). --device cpu
# also runs on the login node, but its panel public inputs are the CPU ones, so it does not verify the CUDA crossing:
python chpc_x/x_history_probe.py --device cuda:0 --initial-from ~/x-history/candidate/X/checkpoint.pt \
  --steps ~/x-history/candidate-steps/*.pt --out ~/x-history-probe.json
python -c "import json,os; r=json.load(open(os.path.expanduser('~/x-history-probe.json'))); print('first zero-service step:', r['first_zero_service_step']); print(json.dumps(r['first_service_loss_per_state'][:5], indent=1))"
```

The collector copies `candidate-X-steps.json`, `candidate-steps/*.pt`, `candidate/X/{checkpoint.pt,results.json,runtime.json}`,
`frozen/*.json`, `*root*.json` and `reference/X/checkpoint.pt` into a new archive with SHA256s, lists anything missing,
and exits 3 if nothing was found. It never writes into the job directory. The probe evaluates every saved step on the
fixed pilot-seed panel and reports, per step, greedy goal/residual STOP margins and service; the first step whose greedy
residual decisions all become STOP is the first recorded crossing. If `candidate-steps/` was not saved by that job, the
crossing cannot be located from the saved evidence. Report that result as it is; do not infer it.

## 2. One-command acceptance (sbatch; only after you authorize it)

```bash
bash chpc_x/submit_x_gpu_acceptance.sh --dry-run
bash chpc_x/submit_x_gpu_acceptance.sh                      # soc-gpu-np, 1 GPU, 4 CPUs, 32 GB, 12 h, mail BEGIN/END/FAIL
bash chpc_x/submit_x_gpu_acceptance.sh --run-dir <RUN> --resume
```

Or inside an existing allocation:

```bash
conda activate oran_scheduler
EXTRA_SEEDS="25790023 25791032 25792041 25793050" RUN=$HOME/oran-x-acceptance/x-$(date -u +%Y%m%dT%H%M%SZ) \
  bash chpc_x/run_x_gpu_acceptance.sh; echo "exit=$?"
```

Monitor with `tail -f <RUN>/acceptance.log`, `squeue -u $USER`, `sacct -j <JOBID> --format=JobID,State,ExitCode,Elapsed`.

| Step | What it does | Output |
|---|---|---|
| preflight | fingerprint, config hashes, torch/CUDA/Sionna | `preflight.json` |
| smoke | serialized CPU initial weights; CUDA determinism; CPU vs CUDA greedy on identical weights and inputs | `smoke/gpu_smoke.json` |
| first_update | native first-update replicates on CUDA init, plus the device-matched control | `first_update/*/summary.json` |
| resume | candidate learner, 12 cohorts straight vs interrupted after 8 and resumed; counts accepted updates after the restore | `resume/resume_check.json` |
| train | for every replicate b in `REPLICATES`: candidate C (`X_credit.json`), reference A (`X_native.json`), ablations B (`X_gated_pilot.json`) and D (`X_credit_pooled.json`) | `train/{cand,ref,ablB,ablD}_b*/` |
| eval | 8 predeclared + 4 extra seeds × {greedy, sampled} for every trained model and the initial actor; SU-PF once per seed | `eval/*/<seed>-<mode>.json` |
| accept | `scripts/scientific_phase4_x.py` v2 over ALL declared replicates, then `chpc_x/x_extra_split.py` on the extra seeds (can only turn a PASS into a FAIL) | `acceptance/ACCEPTANCE.json`, `acceptance/EXTRA_SPLIT.json` |

Seeds: pilot 22490017 22491026 22492035 22493044; historical fresh 23590019 23591028; confirmation 24690017 24691026
(predeclared 2026-11-20). Extra replication seeds 25790023 25791032 25792041 25793050 (declared 2026-11-23, never
evaluated by any run). They are needed because the CPU ablation picked C as the GPU candidate after C's results on the
predeclared seeds were known, so those seeds alone cannot confirm C. Run a subset with `STEPS="smoke resume"` etc. `ABLATIONS=""` drops B and C, which takes about
half the training time.

### Exit status: engineering completion is not scientific acceptance

| Exit (Slurm state) | Meaning |
|---|---|
| 0 (COMPLETED) | every step completed and ACCEPTANCE.json says PASS |
| 3 (FAILED) | every step completed; scientific criteria failed (e.g. no learning gain, zero-service replicate) |
| 2 (FAILED) | evidence incomplete or mismatched (a declared replicate or unit missing, binding mismatch) |
| 4 (FAILED) | an engineering step failed; logs, checkpoints, units and ACCEPTANCE.json are kept |

`ENGINEERING_STATUS.json` lists every step and its exit status. `ACCEPTANCE.json` gives a verdict for each replicate and
for the run as a whole, the per-split gains, replicate means, standard deviations and 95% t-intervals, the seeds where
a replicate lost delivery, and a classification (proven learning / stabilization only / inconsistent / failure /
inconclusive). The run passes only if every replicate passes.

## 3. Budget

Historical job 16852770: about 1.5–2 min per 16-TTI native cohort with an update on an RTX 6000 Ada. The credit arms skip
the X critic, so their cohorts are cheaper. Defaults: 4 arms × 3 replicates × 18 cohorts, 24 resume-check cohorts,
about 330 evaluation units (12 seeds), and smoke and first-update checks: about 9–11 h. The job asks for 12 h. A shorter job:
`--cohorts 12` (two blocks) or `ABLATIONS=""`. The credit and gate blocks are 6 cohorts, so give a multiple of 6.

## 4. Result collection

```bash
tar czf x-acceptance-results.tgz -C <RUN> acceptance.log ENGINEERING_STATUS.json preflight.json smoke first_update \
   resume/resume_check.json train/*/results.json train/*/replicate.json eval replicates.json acceptance
```
