#!/bin/bash
#SBATCH --job-name=oran-p5-r3-world
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:35:00
#SBATCH --export=ALL

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
cd "$HOME/oran-deep-scheduler-unified"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "ROUND3_GPU_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "ROUND3_GPU_HOST=$(hostname)"
echo "ROUND3_GPU_BRANCH=$(git branch --show-current)"
test "$(git branch --show-current)" = "phase5/round3-training-world"
nvidia-smi
python - <<'PY'
import torch,sionna
assert torch.cuda.is_available()
print('Torch',torch.__version__,'Sionna',getattr(sionna,'__version__','installed'))
print('GPU',torch.cuda.get_device_name(0))
PY

echo '===== ROUND 3 REAL SIONNA + ORIGINAL PACKET WORLD ====='
python -u scripts/run_phase4_round3_real_sionna_smoke.py --device cuda:0

echo '===== PRESERVE ROUND 2 CAUSAL PHY ====='
python -u scripts/run_service_aware_temporal_csi_smoke.py --real-sionna --phase4-causal --device cuda:0

echo 'ROUND3_WORLD_GPU_PASS'
