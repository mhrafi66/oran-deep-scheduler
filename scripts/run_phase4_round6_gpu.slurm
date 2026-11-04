#!/bin/bash
#SBATCH --job-name=oran-p5-r6-cert
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --export=ALL
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
cd "$HOME/oran-deep-scheduler-unified"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "ROUND6_GPU_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "ROUND6_GPU_HOST=$(hostname)"
echo "ROUND6_GPU_BRANCH=$(git branch --show-current)"
echo "ROUND6_GPU_COMMIT=$(git rev-parse HEAD)"
test "$(git branch --show-current)" = 'phase5/round6-certification'
test "$(git rev-parse --short=7 HEAD)" = '8470971'
nvidia-smi
python - <<'PY'
import torch, sionna
assert torch.cuda.is_available()
print('Torch:',torch.__version__,'Sionna:',sionna.__version__)
print('GPU:',torch.cuda.get_device_name(0))
PY
echo '===== ROUND 6: 21 SIMULTANEOUSLY ACTIVE CELLS, REAL GENERATED SIONNA ====='
python -u scripts/run_phase4_round6_real_sionna_certification.py --device cuda:0
echo '===== ROUND 6: PRESERVE FULL-BAND ROUND 5 CONTRACT ====='
python -u scripts/run_phase4_round5_real_sionna_smoke.py --device cuda:0
echo '===== ROUND 6: PRESERVE HARQ / PHY ROUND 3 CONTRACT ====='
python -u scripts/run_phase4_round3_real_sionna_smoke.py --device cuda:0
printf '%s\n' 'ROUND6_GPU_CERTIFICATION_SUITE_PASS'
