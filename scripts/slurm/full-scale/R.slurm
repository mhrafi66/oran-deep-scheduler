#!/bin/bash
#SBATCH --job-name=oran-R-full-scale
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
set -euo pipefail
echo "NOT AUTHORIZED: reserved full-scale template. Independent exact-source PASS and validated trainer required." >&2
exit 78
