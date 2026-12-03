#!/bin/bash
# v2 (batch use; honours DEADLINE=epoch seconds). SEPARATE A800 X-C run (not continuous with the RTX 6000 Ada campaign; own dir + own hardware record). Fresh process per
# cohort (strict native reload), milestones 128/256/1024 preserved read-only, matched 256-TTI evaluation right after
# cohort 16, then training continues until stopped. Same source tree, config, seeds and evaluator as the RTX campaign.
set -uo pipefail
W=$HOME/ORAN_Campaign21_20261129; SRC=$W/src_x; CFGREL=campaign21/X_C_21cells_40ue_18prb.json; PY=$HOME/miniconda3/envs/oran_scheduler/bin/python
ROOT=/scratch/general/vast/u1472438/oran-campaign21-a800-20261129; A=$ROOT/xc; RUN=$A/run; HIST=$A/history; MS=$A/milestones
mkdir -p $HIST $MS $A/eval; LOG=$A/run.log
exec 9>$A/.writer.lock; flock -n 9 || { echo "another writer" >> $LOG; exit 4; }
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$SRC/src:$SRC/scripts:$SRC"
unset ORAN_RT_CRITIC_IMPL ORAN_RT_CIR_CACHE ORAN_W_ACTOR_IMPL ORAN_W_VMPO_IMPL ORAN_RWT_TEACHER_IMPL
cd $SRC
CMP=(); [[ -f $A/hardware.json ]] && CMP=(--compare $A/hardware.json)
$PY $W/scripts/env_manifest.py --source $SRC --config $SRC/configs/$CFGREL --out $A/env-$(date +%H%M%S).json "${CMP[@]}" >> $LOG 2>&1 || { echo "MANIFEST/HARDWARE CHECK FAILED" >> $LOG; exit 3; }
[[ -f $A/hardware.json ]] || cp $(ls $A/env-*.json | head -1) $A/hardware.json
done_n() { [[ -f $RUN/checkpoint.pt ]] && $PY -c "
import sys,torch;sys.path.insert(0,'$SRC/src')
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
print(unpack(torch.load('$RUN/checkpoint.pt',map_location='cpu',weights_only=False))['next_cohort'])" || echo 0; }
preserve() { local m; for m in 8 16 64; do t=$MS/tti_$(printf %04d $((16*m))).pt; s=$HIST/cohort_$(printf %03d $m).pt
  [[ -f $t || ! -f $s ]] && continue; cp -p $s $t && chmod a-w $t && sha256sum $t >> $MS/SHA256SUMS && echo "$(date -Is) PRESERVED $t" >> $LOG; done
  [[ -f $MS/tti_0000.pt || ! -f $RUN/steps/initial.pt ]] || { cp -p $RUN/steps/initial.pt $MS/tti_0000.pt; chmod a-w $MS/tti_0000.pt; }; }
evaluate() { local m=$1 T=$(printf %04d $((16*$1))); [[ -f $A/eval/tti_$T/EVAL_DONE ]] && return
  rm -rf $A/eval/tti_$T; echo "$(date -Is) EVAL start tti_$T" >> $LOG
  $PY -u $W/scripts/eval21_x.py --source $SRC --config $CFGREL --checkpoint $MS/tti_$T.pt --seeds 28111907 28112916 --out $A/eval/tti_$T >> $A/eval/tti_$T.log 2>&1 \
    && touch $A/eval/tti_$T/EVAL_DONE && echo "$(date -Is) EVAL done tti_$T" >> $LOG || echo "$(date -Is) EVAL FAILED tti_$T" >> $LOG; }
completed=$(done_n); fails=0; maxc=0
left() { [[ -n "${DEADLINE:-}" ]] && echo $(( DEADLINE - $(date +%s) )) || echo 999999; }
while (( completed < 64 )); do
  if (( completed >= 16 )) && [[ ! -f $A/eval/tti_0256/EVAL_DONE ]]; then
    (( $(left) > 4200 )) || { echo "$(date -Is) stop: $(left)s left < 4200s needed for the 256-TTI eval" >> $LOG; exit 0; }
    evaluate 16; fi
  need=$(( maxc > 0 ? maxc * 3 / 2 + 120 : 900 ))
  (( $(left) > need )) || { echo "$(date -Is) stop: $(left)s left < ${need}s next-cohort estimate" >> $LOG; exit 0; }
  t0=$SECONDS
  $PY -u $W/scripts/timed_x.py --source $SRC --config $CFGREL --run-dir $RUN --cohorts $((completed+1)) --behavior-seed-offset 0 --device cuda:0 --save-steps >> $A/train.log 2>&1
  new=$(done_n)
  if (( new != completed + 1 )); then fails=$((fails+1)); echo "$(date -Is) cohort invocation failed (next_cohort=$new) fail#$fails" >> $LOG; (( fails >= 2 )) && exit 8; continue; fi
  cp -p $RUN/checkpoint.pt $HIST/cohort_$(printf %03d $new).pt; completed=$new; fails=0; dt=$((SECONDS-t0)); (( dt > maxc )) && maxc=$dt
  echo "$(date -Is) cohort $((new-1)) committed in $((SECONDS-t0))s, durable=$new ($((16*new))/1024 TTIs)" >> $LOG; preserve
done
(( $(left) > 4200 )) && evaluate 64; [[ -f $A/eval/tti_1024/EVAL_DONE ]] && touch $A/MILESTONE_DONE; echo "$(date -Is) MILESTONE 1024 reached" >> $LOG
