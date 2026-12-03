#!/bin/bash
#SBATCH --job-name=rwt-t_pf_temporal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=rwt-t_pf_temporal-%j.log
set -euo pipefail
: "${ORAN_RWT_SOURCE:?Set ORAN_RWT_SOURCE to the isolated release directory}"
: "${ORAN_RWT_RUN_ROOT:?Set ORAN_RWT_RUN_ROOT to a new experiment root}"
cd "$ORAN_RWT_SOURCE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
resume_args=()
if [[ -n "${ORAN_RWT_RESUME:-}" ]]; then resume_args=(--resume "$ORAN_RWT_RESUME"); fi
exec python scripts/run_rwt_pilot.py --config configs/rwt/pilots/t_pf_temporal_pilot.json --output "$ORAN_RWT_RUN_ROOT/t_pf_temporal-${SLURM_JOB_ID}" "${resume_args[@]}" --device cuda:0 --seconds 6600 --safety-seconds 300
