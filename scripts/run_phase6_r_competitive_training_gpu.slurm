#!/bin/bash
#SBATCH --job-name=oran-r-competitive
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --export=ALL
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
RUN_DIR="${ORAN_MULTI_RUN_DIR:-$HOME/ORAN_R_Competitive_Training_3cell}"
EPISODES="${ORAN_MULTI_EPISODES:-2}"
ACTIVE_CELLS="${ORAN_MULTI_ACTIVE_CELLS:-3}"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.exclusive.lock"
flock -n 9 || { echo 'STOP: Campaign already running'; exit 1; }
echo "R_MULTIUSER_JOB=$SLURM_JOB_ID host=$(hostname)"
nvidia-smi
python -u scripts/run_phase6_r_competitive_training.py \
  --episodes "$EPISODES" \
  --active-cells "$ACTIVE_CELLS" \
  --seed 20271190 \
  --run-dir "$RUN_DIR" \
  ${ORAN_MULTI_RESUME:+--resume}
echo R_MULTIUSER_GPU_ACCEPTANCE_PASS
