#!/bin/bash
#SBATCH --job-name=oran-r-5d1
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --export=ALL
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
test "$(git branch --show-current)" = \
  "phase6/r-physical-trajectory-slice5d1"
test "$(git rev-parse --short=7 HEAD)" = "fe85bd3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
echo "R_SLICE5D1_JOB_ID=${SLURM_JOB_ID}"
echo "R_SLICE5D1_HOST=$(hostname)"
nvidia-smi
python -u scripts/run_phase6_r_5d1_record_physical.py
python -m pytest -q -x -rs -p no:cacheprovider \
 tests/rl/test_phase6_r_physical_trajectory.py \
 tests/simulator/test_phase6_r_phy_bridge.py \
 tests/simulator/test_phase6_r_report_adapter.py \
 tests/simulator/test_phase4_round3_world.py \
 tests/rl/test_phase6_r_actor.py \
 tests/rl/test_phase6_r_prefix_ppo.py
echo "R_SLICE5D1_GPU_REGRESSION_PASS"
