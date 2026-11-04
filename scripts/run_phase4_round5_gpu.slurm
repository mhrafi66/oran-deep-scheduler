#!/bin/bash
#SBATCH --job-name=oran-p5-r5-band
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:45:00
#SBATCH --export=ALL
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
cd "$HOME/oran-deep-scheduler-unified"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "ROUND5_GPU_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "ROUND5_GPU_HOST=$(hostname)"
echo "ROUND5_GPU_BRANCH=$(git branch --show-current)"
test "$(git branch --show-current)" = "phase5/round5-fullband-phy"
test "$(git rev-parse --short=7 HEAD)" = "7cc9bca"
nvidia-smi
python - <<'PY'
import torch,sionna
assert torch.cuda.is_available()
print('Torch:',torch.__version__,'CUDA:',torch.version.cuda)
print('Sionna:',getattr(sionna,'__version__','unknown'))
print('GPU:',torch.cuda.get_device_name(0))
PY
echo '===== FULL-BAND GENERATION + COUPLED PHY + NR TBS ====='
python -u scripts/run_phase4_round5_real_sionna_smoke.py --device cuda:0
echo '===== PRESERVED ROUND 4 COUPLED REDUCED-BAND SMOKE ====='
python -u scripts/run_phase4_round4_real_sionna_smoke.py --device cuda:0
printf '%s\n' 'ROUND5_FULLBAND_GPU_PASS'
