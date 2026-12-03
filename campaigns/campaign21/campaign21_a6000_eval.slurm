#!/bin/bash
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --gres=gpu:a6000:1
#SBATCH --nodelist=notch368
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/general/vast/u1472438/oran-campaign21-a6000-20261129/logs/%x-%j.log
# Matched evaluation: starting model vs. the preserved milestone checkpoint (M cohorts = 16*M fresh TTIs), common
# development seeds 28111907 28112916 (RWT held-out seeds; not X-reserved, not training), greedy + sampled, PF baselines.
# Reads only the read-only milestone file; writes only $A/eval/tti_XXXX (never the training run directory).
set -euo pipefail
: "${ARM:?}"; : "${M:?}"
W=$HOME/ORAN_Campaign21_20261129; ROOT=/scratch/general/vast/u1472438/oran-campaign21-a6000-20261129; A=$ROOT/$ARM
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python; SEEDS="28111907 28112916"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ORAN_RT_CRITIC_IMPL ORAN_RT_CIR_CACHE ORAN_W_ACTOR_IMPL ORAN_W_VMPO_IMPL ORAN_RWT_TEACHER_IMPL || true
case "$ARM" in
  r|t) SRC=$W/src_rt; CFG=$SRC/configs/rwt/fullscale/${ARM}_21cells_40ue_18prb_512cohorts.json; export ORAN_RWT_TEACHER_IMPL=graph ORAN_RT_CRITIC_IMPL=exact ORAN_RT_CIR_CACHE=768 ;;
  w)   SRC=$W/src_w; CFG=$SRC/configs/rwt/fullscale/w_21cells_40ue_18prb_512cohorts.json; export ORAN_RWT_TEACHER_IMPL=graph ORAN_W_ACTOR_IMPL=exact_fast ORAN_W_VMPO_IMPL=cached ;;
  xa)  SRC=$W/src_x; CFGREL=campaign21/X_A_21cells_40ue_18prb.json; CFG=$SRC/configs/$CFGREL; export ORAN_RT_CRITIC_IMPL=graph ;;
  xc)  SRC=$W/src_x; CFGREL=campaign21/X_C_21cells_40ue_18prb.json; CFG=$SRC/configs/$CFGREL ;;
esac
export PYTHONPATH="$SRC/src:$SRC/scripts:$SRC"; cd "$SRC"
T=$(printf %04d $((16*M))); CK=$A/milestones/tti_$T.pt; OUT=$A/eval/tti_$T; mkdir -p $A/eval
[[ -f "$CK" ]] || { echo "missing $CK"; exit 5; }; [[ ! -e "$OUT" ]] || { echo "exists $OUT"; exit 6; }
echo "EVAL ARM=$ARM M=$M ck=$CK job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
$PY $W/scripts/env_manifest.py --source "$SRC" --config "$CFG" --out "$A/eval/tti_$T.env.json" --compare "$A/hardware.json"
if [[ "$ARM" =~ ^(r|t|w)$ ]]; then
  CAMPAIGN_SOURCE=$SRC $PY -u $W/scripts/timed_rwt.py --config "$CFG" --output "$OUT" --device cuda:0 --evaluate-only --resume "$CK" --seconds 10000 --safety-seconds 60
else
  $PY -u $W/scripts/eval21_x.py --source "$SRC" --config "$CFGREL" --checkpoint "$CK" --seeds $SEEDS --out "$OUT"
fi
touch "$OUT/EVAL_DONE"; echo "EVAL end=$(date -Is)"
ROOT=$ROOT $PY $W/scripts/interim_report.py > /dev/null || true
