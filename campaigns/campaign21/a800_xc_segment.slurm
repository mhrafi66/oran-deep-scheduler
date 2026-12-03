#!/bin/bash
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/general/vast/u1472438/oran-campaign21-a800-20261129/logs/%x-%j.log
# Fallback/continuation segment for the SEPARATE A800 X-C run. Queues its own successor first (afterany), then resumes
# the A800 run from its last durable cohort (hardware check vs the A800 run's hardware.json). Cap 30 segments.
A=/scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc; S=$HOME/ORAN_Campaign21_20261129/scripts
echo "A800 XC SEG=$SEG job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
[[ -f $A/STOP || -f $A/MILESTONE_DONE ]] && { echo "STOP/MILESTONE_DONE present"; exit 0; }
n=$(ls $A/../logs/a800-xc-s*.log 2>/dev/null | wc -l); (( n <= 30 )) || { echo "segment cap"; exit 7; }
nxt=$(env $(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /") sbatch --parsable --job-name=a800-xc-s$((SEG+1)) --dependency=afterany:$SLURM_JOB_ID --export=ALL,SEG=$((SEG+1)) $S/a800_xc_segment.slurm)
echo "queued successor $nxt"
DEADLINE=$(( $(date +%s) + 10800 - 420 )) $S/run_a800_xc_v2.sh; rc=$?
echo "run rc=$rc end=$(date -Is)"; tail -3 $A/run.log; exit $rc
