#!/bin/bash
#SBATCH --job-name=rwt-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=rwt-eval-%j.log
set -euo pipefail
: "${ORAN_RWT_SOURCE:?Set isolated release directory}"
: "${ORAN_RWT_RUN_ROOT:?Set experiment root}"
: "${ORAN_RWT_CONFIG:?Set exact training config path}"
: "${ORAN_RWT_CHECKPOINT:?Set immutable cohort checkpoint}"
cd "$ORAN_RWT_SOURCE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python scripts/run_rwt_pilot.py --config "$ORAN_RWT_CONFIG" --resume "$ORAN_RWT_CHECKPOINT" --output "$ORAN_RWT_RUN_ROOT/evaluation-${SLURM_JOB_ID}" --device cuda:0 --evaluate-only
