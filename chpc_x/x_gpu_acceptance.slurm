#!/bin/bash
#SBATCH --job-name=x-acceptance
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Account, partition, mail, chdir, output and RUN are supplied by submit_x_gpu_acceptance.sh on the sbatch line.
set -euo pipefail
: "${X_SOURCE:?X_SOURCE (absolute source path) must be exported by the submit script}"
: "${RUN:?RUN (absolute run directory) must be exported by the submit script}"
source "${X_CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "${X_CONDA_ENV:-oran_scheduler}"
echo "job ${SLURM_JOB_ID:-none} node $(hostname) gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
exec bash "$X_SOURCE/chpc_x/run_x_gpu_acceptance.sh"
