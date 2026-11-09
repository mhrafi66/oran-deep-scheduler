#!/bin/bash
#SBATCH --job-name=oran-r-5e2-train
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --export=ALL

set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

test "$(git branch --show-current)" = 'phase6/r-iterative-ppo-slice5e2'
git merge-base --is-ancestor 6913c1e HEAD

RUN_DIR="${ORAN_RUN_DIR:-$HOME/ORAN_PhaseVI_R_5E2_campaign}"
EPISODES="${ORAN_EPISODES:-2}"
SEED="${ORAN_SEED:-20261110}"
mkdir -p "$RUN_DIR"
# Prevent two queued jobs from updating one Adam state/checkpoint concurrently.
exec 9>"$RUN_DIR/.exclusive-training.lock"
flock -n 9 || { echo 'STOP: Another job owns the campaign directory'; exit 1; }

echo "R_SLICE5E2_JOB_ID=$SLURM_JOB_ID"
echo "R_SLICE5E2_GPU_HOST=$(hostname)"
echo "R_SLICE5E2_RUN_DIR=$RUN_DIR"
echo "R_SLICE5E2_EPISODES_TOTAL=$EPISODES"
nvidia-smi
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'No GPU available'
torch.cuda.set_device(0)
x=torch.empty(1,device='cuda:0'); del x
print('R_SLICE5E2_CUDA_INITIALIZED_PASS',torch.cuda.get_device_name(0),flush=True)
PY

if [ "${ORAN_TESTS:-0}" = 1 ]; then
    echo '===== ITERATIVE TRAINING CONTRACT TESTS ====='
    python -m pytest -q -x -p no:cacheprovider \
      tests/rl/test_phase6_r_iterative_training.py \
      tests/rl/test_phase6_r_physical_update.py
fi

ARGS=(--episodes "$EPISODES" --seed "$SEED" --run-dir "$RUN_DIR")
if [ -s "$RUN_DIR/latest.pt" ]; then
    ARGS+=(--resume)
    echo 'R_SLICE5E2_RESUME_FROM_LATEST'
else
    FIRST="$HOME/ORAN_PhaseVI_R_5E1_first_update.pt"
    test -s "$FIRST" || { echo "Missing initial Slice 5E1 weights: $FIRST"; exit 1; }
    ARGS+=(--init-checkpoint "$FIRST")
    echo 'R_SLICE5E2_INITIALIZED_FROM_5E1_WEIGHTS'
fi

python -u scripts/run_phase6_r_5e2_training.py "${ARGS[@]}"

test -s "$RUN_DIR/latest.pt"
test -s "$RUN_DIR/metrics.jsonl"
echo 'R_SLICE5E2_SLURM_CAMPAIGN_ACCEPTANCE_PASS'
