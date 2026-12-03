#!/bin/bash
#SBATCH --job-name=oran-S-acceptance
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
cd "${ORAN_WORKTREE:?Set ORAN_WORKTREE to the isolated integrated checkout}"
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
python -u scripts/run_phase4_integrated.py --config configs/acceptance/S.json --run-dir "${ORAN_RUN_ROOT:?Set unique ORAN_RUN_ROOT}/S" --cohorts 3
