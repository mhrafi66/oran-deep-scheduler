#!/bin/bash
#SBATCH --job-name=oran-p5-r2-causal-phy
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

echo "ROUND2_GPU_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "ROUND2_GPU_HOST=$(hostname)"
echo "ROUND2_GPU_BRANCH=$(git branch --show-current)"
echo "ROUND2_GPU_COMMIT=$(git rev-parse HEAD)"
test "$(git branch --show-current)" = "phase5/round2-causal-phy"
test -f src/oran_scheduler/simulator/phase4_causal_phy.py
nvidia-smi
python - <<'PY'
import torch, sionna
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
assert torch.cuda.is_available(), 'No GPU in allocation'
print('GPU:', torch.cuda.get_device_name(0))
print('Sionna:', getattr(sionna, '__version__', 'installed'))
PY

echo "===== SIONNA LOW-LEVEL CAUSAL INVARIANCE ====="
python -m pytest -q -rs -p no:cacheprovider tests/simulator/test_phase4_causal_phy_sionna.py

echo "===== PHASE IV CAUSAL GENERATED-CHANNEL SMOKE ====="
python -u scripts/run_service_aware_temporal_csi_smoke.py \
  --real-sionna --phase4-causal --device cuda:0

echo "===== PRESERVED LEGACY TASK-7 SMOKE ====="
python -u scripts/run_service_aware_temporal_csi_smoke.py \
  --real-sionna --device cuda:0

echo "ROUND2_CAUSAL_GPU_PASS"
