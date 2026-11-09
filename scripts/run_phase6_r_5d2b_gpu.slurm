#!/bin/bash
#SBATCH --job-name=oran-r-5d2b
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:40:00
#SBATCH --export=ALL

set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
test "$(git branch --show-current)" = "phase6/r-ppo-minibatch-slice5d2b"
test "$(git rev-parse --short=7 HEAD)" = "50e3572"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

echo "R_SLICE5D2B_JOB_ID=${SLURM_JOB_ID}"
echo "R_SLICE5D2B_HOST=$(hostname)"
nvidia-smi

python -u scripts/run_phase6_r_5d2b_ppo_dry_run.py

python -m pytest -q -x -rs -p no:cacheprovider \
  tests/rl/test_phase6_r_physical_minibatch.py \
  tests/rl/test_phase6_r_physical_values.py \
  tests/rl/test_phase6_r_physical_trajectory.py \
  tests/rl/test_phase6_r_prefix_ppo.py \
  tests/rl/test_phase6_r_network_critic.py

echo "R_SLICE5D2B_GPU_REGRESSION_PASS"
