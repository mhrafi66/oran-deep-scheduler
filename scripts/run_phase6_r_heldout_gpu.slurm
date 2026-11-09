#!/bin/bash
#SBATCH --job-name=oran-r-eval
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --export=ALL
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
RUN_DIR="$HOME/ORAN_PhaseVI_R_Heldout_Eval"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.evaluation.lock"
flock -n 9 || { echo 'ERROR: evaluation already running'; exit 1; }
echo "R_HELDOUT_JOB_ID=$SLURM_JOB_ID"
echo "R_HELDOUT_HOST=$(hostname)"
nvidia-smi
python -m pytest -q -x -p no:cacheprovider tests/rl/test_phase6_r_heldout_metrics.py
python -u scripts/run_phase6_r_heldout_checkpoint_eval.py \
  --episodes "${ORAN_EVAL_EPISODES:-12}" \
  --seed 20270301 \
  --out-dir "$RUN_DIR" \
  --resume
printf '\nR_HELDOUT_SLURM_ACCEPTANCE_PASS\n'
