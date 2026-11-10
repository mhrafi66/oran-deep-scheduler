#!/bin/bash
#SBATCH --job-name=oran-r-competition
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --export=ALL
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
echo "R_COMPETITIVE_JOB_ID=$SLURM_JOB_ID"
echo "R_COMPETITIVE_GPU_HOST=$(hostname)"
nvidia-smi
python -m pytest -q -x -p no:cacheprovider tests/rl/test_phase6_r_reported_pf.py
OUT_DIR="${ORAN_OUT_DIR:-$HOME/ORAN_PhaseVI_R_Competition_${ORAN_ACTIVE_CELLS:-3}cell}"
python -u scripts/run_phase6_r_competitive_eval.py \
    --scenarios "${ORAN_SCENARIOS:-2}" \
    --active-cells "${ORAN_ACTIVE_CELLS:-3}" \
    --seed 20271101 \
    --out-dir "$OUT_DIR" \
    --resume
if [ "${ORAN_SCENARIOS:-2}" -ge 2 ]; then
    echo R_COMPETITIVE_GPU_ACCEPTANCE_PASS
fi
