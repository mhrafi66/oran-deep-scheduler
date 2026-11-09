#!/bin/bash
#SBATCH --job-name=oran-r-5e1
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --export=ALL

set -euo pipefail

cd "$HOME/oran-deep-scheduler-unified"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler

export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

echo "R_SLICE5E1_JOB_ID=$SLURM_JOB_ID"
echo "R_SLICE5E1_GPU_HOST=$(hostname)"

nvidia-smi

echo "===== OPTIMIZER REGRESSION TESTS ====="

python -m pytest -q -x -p no:cacheprovider \
  tests/rl/test_phase6_r_physical_update.py

echo "===== FIRST REAL-PHYSICAL PPO UPDATE ====="

python -u scripts/run_phase6_r_5e1_first_ppo_update.py

echo "===== VERIFY TRAINING OUTPUT ====="

test -s "$HOME/ORAN_PhaseVI_R_5E1_first_update.pt"

echo "R_SLICE5E1_SLURM_ACCEPTANCE_PASS"
