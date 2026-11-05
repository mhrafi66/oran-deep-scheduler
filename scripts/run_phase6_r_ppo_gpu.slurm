#!/bin/bash
#SBATCH --job-name=oran-p6-r-ppo4
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=30G
#SBATCH --time=00:20:00
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
test "$(git branch --show-current)" = "phase6/r-ppo-slice4"
git merge-base --is-ancestor phase6-r-network-critic-slice3-v1 HEAD
printf "%s  %s\n" "fa84e3ce44ad55110064c996ed0568b272af5d3dfddffdea225cac3373ff7f82" \
  src/oran_scheduler/rl/phase6_r_prefix_ppo.py | sha256sum -c -
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
printf 'R_PREFIX_PPO_GPU_JOB_ID=%s\n' "$SLURM_JOB_ID"
printf 'R_PREFIX_PPO_GPU_HOST=%s\n' "$(hostname)"
printf 'R_PREFIX_PPO_GPU_PARENT=%s\n' "$(git rev-parse --short=7 HEAD)"
nvidia-smi
python - <<'PY'
import torch
print('Torch:',torch.__version__,'GPU:',torch.cuda.get_device_name(0),flush=True)
assert torch.cuda.is_available()
PY
python scripts/run_phase6_r_ppo_smoke.py \
  --device cuda:0 --warmup 1 --iterations 2 --memory-ceiling-gib 36
python -m pytest -q -x -rs -p no:cacheprovider \
  tests/rl/test_phase6_r_prefix_ppo.py \
  tests/rl/test_phase6_r_actor.py \
  tests/rl/test_phase6_r_critic.py \
  tests/rl/test_phase6_r_network_critic.py
printf 'PHASE6_R_PREFIX_PPO_SLICE4_GPU_ACCEPTANCE_PASS\n'
