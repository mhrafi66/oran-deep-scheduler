#!/bin/bash
#SBATCH --job-name=oran-p6-r-netv64
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
set -euo pipefail
cd "$HOME/oran-deep-scheduler-unified"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0

echo "R_NETWORK_CRITIC_SLICE3_GPU_JOB_ID=${SLURM_JOB_ID}"
echo "R_NETWORK_CRITIC_SLICE3_GPU_HOST=$(hostname)"
echo "R_NETWORK_CRITIC_SLICE3_BRANCH=$(git branch --show-current)"
echo "R_NETWORK_CRITIC_SLICE3_PARENT=$(git rev-parse --short=7 HEAD)"
test "$(git branch --show-current)" = "phase6/r-network-critic-slice3" || { echo 'Wrong validation branch'; exit 1; }
git merge-base --is-ancestor phase6-r-critic-slice2-v1 HEAD
printf '%s  %s\n' \
  '4a77687b2f5a0cc2b895021ea69af605e730e6a0cbac95e24bfb143e7d49d272' \
  src/oran_scheduler/rl/phase6_r_network_critic.py | sha256sum -c -
nvidia-smi
python -c 'import torch; print("Torch",torch.__version__,"GPU",torch.cuda.get_device_name(0))'
python scripts/run_phase6_r_network_critic_smoke.py --device cuda:0 --iterations 3 --warmup 1 --memory-ceiling-gib 36
python -m pytest -q -x -rs -p no:cacheprovider tests/rl/test_phase6_r_network_critic.py
python -m pytest -q -x -rs -p no:cacheprovider tests/rl/test_phase6_r_critic.py tests/rl/test_phase6_r_actor.py
printf 'PHASE6_R_NETWORK_CRITIC_GPU_ACCEPTANCE_PASS\n'
