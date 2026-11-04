#!/bin/bash
#SBATCH --job-name=oran-p6-r-actor
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --export=ALL
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "PHASE6_R_ACTOR_GPU_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "PHASE6_R_ACTOR_GPU_HOST=$(hostname)"
echo "PHASE6_R_ACTOR_BRANCH=$(git branch --show-current)"
echo "PHASE6_R_ACTOR_COMMIT=$(git rev-parse --short=7 HEAD)"
test "$(git rev-parse --short=7 HEAD)" = 6bc9059
nvidia-smi
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'Must have allocated GPU'
print('torch',torch.__version__,'GPU',torch.cuda.get_device_name(0))
PY
python -u scripts/run_phase6_r_actor_smoke.py --device cuda:0 --users 10 --warmup 3 --iters 15 --memory-ceiling-gib 36
python -m pytest -q -x -p no:cacheprovider tests/rl/test_phase6_r_actor.py
printf '%s\n' 'PHASE6_R_ACTOR_GPU_ACCEPTANCE_PASS'
