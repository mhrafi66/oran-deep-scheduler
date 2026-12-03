#!/bin/bash
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/general/vast/u1472438/oran-campaign21-20261129/logs/%x-%j.log
# X-C 21-cell continuity proof (isolated outputs). MODE=A: cohorts 0-1 in ONE process. MODE=B1: cohort 0, exit.
# MODE=B2 (separate Slurm job, afterok B1): strict reload, cohort 1. Whichever finishes last runs the bitwise comparison.
set -euo pipefail
: "${MODE:?}"
W=$HOME/ORAN_Campaign21_20261129; ROOT=/scratch/general/vast/u1472438/oran-campaign21-20261129/xc_continuity
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python; SRC=$W/src_x; CFGREL=campaign21/X_C_21cells_40ue_18prb.json
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$SRC/src:$SRC/scripts:$SRC"
unset ORAN_RT_CRITIC_IMPL ORAN_RT_CIR_CACHE ORAN_W_ACTOR_IMPL ORAN_W_VMPO_IMPL ORAN_RWT_TEACHER_IMPL || true
cd "$SRC"; mkdir -p "$ROOT"
case "$MODE" in A) D=$ROOT/A; N=2;; B1) D=$ROOT/B; N=1;; B2) D=$ROOT/B; N=2;; *) exit 2;; esac
[[ "$MODE" == B2 ]] || [[ ! -e "$D" ]] || { echo "existing $D" >&2; exit 6; }
mkdir -p "$D"
echo "MODE=$MODE job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
$PY $W/scripts/env_manifest.py --source "$SRC" --config "$SRC/configs/$CFGREL" --out "$D/env-$MODE.json"
[[ "$MODE" == B2 ]] && cp -p "$D/checkpoint.pt" "$D/checkpoint_after_B1.pt"
$PY -u $W/scripts/timed_x.py --source "$SRC" --config "$CFGREL" --run-dir "$D" --cohorts $N --behavior-seed-offset 0 \
    --device cuda:0 --save-steps 2>&1 | tee "$D/train-$MODE.log"
touch "$D/DONE-$MODE"
echo "MODE=$MODE end=$(date -Is)"
if [[ -f $ROOT/A/DONE-A && -f $ROOT/B/DONE-B2 && ! -f $ROOT/COMPARED ]]; then
  touch $ROOT/COMPARED
  $PY $W/scripts/compare_ckpt.py $ROOT/A/checkpoint.pt $ROOT/B/checkpoint.pt --steps cohort00.pt cohort01.pt initial.pt \
      --source "$SRC" --out $ROOT/CONTINUITY.json && echo "CONTINUITY: BITWISE IDENTICAL" || { echo "CONTINUITY: DIFFERENCES"; exit 9; }
fi
