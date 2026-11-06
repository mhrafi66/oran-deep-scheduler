#!/bin/bash
#SBATCH --job-name=oran-r-5b-phy
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --export=ALL

set -euo pipefail

cd "$HOME/oran-deep-scheduler-unified"

test "$(git branch --show-current)" = \
  "phase6/r-phy-bridge-slice5b"
test "$(git rev-parse --short=7 HEAD)" = "e2492bf"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler

export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

echo "R_SLICE5B_JOB_ID=${SLURM_JOB_ID}"
echo "R_SLICE5B_GPU_HOST=$(hostname)"

nvidia-smi

echo "===== REAL ARCHITECTURE R ACTION AND SIONNA PHY ====="
python -u scripts/run_phase6_r_5b_real_actor_tti.py

echo "===== GPU REGRESSION TESTS ====="
python -m pytest -q -x -rs -p no:cacheprovider \
  tests/simulator/test_phase6_r_phy_bridge.py \
  tests/simulator/test_phase6_r_report_adapter.py \
  tests/rl/test_phase6_r_actor.py \
  tests/rl/test_phase6_r_prefix_ppo.py

echo "R_SLICE5B_GPU_REGRESSION_PASS"
