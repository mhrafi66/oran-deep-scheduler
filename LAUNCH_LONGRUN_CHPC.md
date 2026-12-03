# R/W/T 15-cell long-run release — CHPC

## Scope and limitations

This is a new, separately fingerprinted **extended experimental training** variant of the supplied RWT pilot, not a claim of full-21-cell acceptance. The original source package remains untouched. The native actor architectures (R PPO, W V-MPO, T exact-subset PPO), physical Sionna PHY and packet/HARQ logic remain unchanged. The original pilot gate remains for pilot configs; the explicit scale schema opens 15- and 18-cell fixed-protocol campaigns.

**Default campaign per architecture:** 15 simultaneously active cells × 40 UEs/cell × 18 PRBs (6.6 MHz training band), 512 fully closed 16-TTI cohorts, 8192 main TTIs, physical gamma=1 and lambda=.95, teacher-to-autonomous PF curriculum. Each architecture has its own 512-cohort run and separate checkpoint chain. A different model and checkpoint is trained for each architecture. Each cohort resets packet traffic and radio-world initialization; this is not one continuous 4096+528 TTI episode. Prices stay frozen at 0.1; no dual updates; it is not a guarantee of constraint feasibility or convergence.

**Full-scale GPU status:** NOT tested here on CHPC; previous smaller physical GPU acceptance covered only 2 cells × 12 UEs. First actual fullscale cohort may expose OOM/runtime/throughput bottlenecks. The included per-job checkpoints protect committed work. Slurm chooses 80 GB RAM and a 46-GB NVIDIA RTX A6000 on `notch367`, 1 GPU, 4 CPUs, 8h per segment. Node pinning preserves the strict GPU runtime contract on resume. Once jobs start, they run automatically; no further interactive tests or manual copy/paste are built into this package. As a consequence, a campaign that fails its first large-scale cohort will fail rather than silently reduce the workload. Training is intentionally **not** auto-submitted from this artifact.

## Install and submit

1. Upload `ORAN_RWT_15Cell_LongRun_20261119.zip` and its `.sha256` companion into CHPC home. On CHPC **login node**:

```bash
cd "$HOME"
sha256sum -c ORAN_RWT_15Cell_LongRun_20261119.zip.sha256
unzip -q ORAN_RWT_15Cell_LongRun_20261119.zip
export ORAN_RWT_SOURCE="$HOME/ORAN_RWT_15Cell_LongRun_20261119"
# preflight only for package integrity; no extra physical testing
python "$ORAN_RWT_SOURCE/scripts/verify_rwt_release.py"
# submit 3 dependent chains, default 32 consecutive 8-hour segments per architecture
bash "$ORAN_RWT_SOURCE/scripts/submit_rwt_long.sh"
```

The submit helper prints the campaign output root. **Run the submission helper only once**. It creates 32 dependency-chained jobs for R, W, and T each (96 jobs in total); each runs until its wall-safety margin, then the following job resumes from the previous committed checkpoint. If the job chain expires without finishing all 512 cohorts, more segments must be submitted manually; no auto-creation of future jobs is claimed. The job with an error prevents later afterok-dependent jobs from running. You may reduce the number of queued segments by setting `RWT_SEGMENTS=12` before submission. The cluster's job-limit/account policy may reject long chains; only jobs actually accepted by `sbatch` are submitted.

## Notifications and logs

Email for each started/completed/failed Slurm job: `u1472438@umail.utah.edu` (`BEGIN,END,FAIL`). Each job has a separate log under `<campaign root>/slurm/`. Main cohort logs/JSON, complete checkpoint and immutable audit provenance are under `<campaign root>/<r|w|t>/segment-N/`. To monitor:

```bash
squeue --me
export ORAN_RWT_CAMPAIGN_ROOT="<exact printed campaign root>"
bash "$ORAN_RWT_SOURCE/scripts/rwt_long_status.sh"
```

The source fingerprint is stored in `RWT_SOURCE_SHA256`; the source must not be modified after submission, because exact source/config/CUDA runtime matching is required for resume. A separate future held-out GPU evaluation is necessary to establish whether trained greedy policies improve; successful training alone is not scientific acceptance. 15-cell pilot has not been measured, so resource consumption and completion time are unknown.

## Resource controls

- Default 15 cells. 18-cell configs are included; for an **entirely separate new campaign**, set `RWT_CELLS=18` before running the submit helper. Do not mix 15- and 18-cell checkpoints.
- 40 UEs/cell, 18 PRBs and 16-TTI closed episodes are frozen in this release. This preserves full 40-slot workload and a low-BWP training setting. This is **not** a full 100-MHz/273-PRB evaluation.
- This release deliberately does not submit baselines, broad ablations, or final evaluation jobs. It trains only improved R/W/T.
