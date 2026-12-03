#!/bin/bash
# Uses the interactive allocation (notch501, RTX A6000 = same model as the W a6000 chain) for W:
# hold queued W job -> train to 256 TTIs -> local matched 256-TTI eval -> keep training -> release queued W job.
S=$HOME/ORAN_Campaign21_20261129/scripts; ROOT=/scratch/general/vast/u1472438/oran-campaign21-a6000-20261129; LOG=$ROOT/w/local_notch501.log
QW=17572366; ME=$SLURM_JOB_ID
release() { scontrol release $QW 2>/dev/null; echo "$(date -Is) released queued W job $QW" >> $LOG; }
trap release EXIT
left() { local L=$(squeue -j $ME -h -o %L); IFS=: read -r a b c <<< "$L"; [[ -z "$c" ]] && { c=$b; b=$a; a=0; }; [[ $a == *-* ]] && a=$(( ${a%-*}*24 + ${a#*-} )); echo $(( 10#$a*3600 + 10#$b*60 + 10#$c )); }
echo "$(date -Is) start on $(hostname) job $ME; $(left)s left" >> $LOG
ARM=w SEG=90 CHAIN=0 MILESTONE=16 WALL=$(( $(left) - 900 )) NO_EVAL_SUBMIT=1 bash $S/local_a6000_segment.sh >> $ROOT/logs/local-w-s90.log 2>&1; echo "$(date -Is) seg90 rc=$?" >> $LOG
if [[ -f $ROOT/w/milestones/tti_0256.pt && ! -f $ROOT/w/eval/tti_0256/EVAL_DONE ]]; then
  echo "$(date -Is) local 256-TTI eval start" >> $LOG
  ARM=w M=16 bash $S/campaign21_a6000_eval.slurm >> $ROOT/logs/local-w-eval256.log 2>&1; echo "$(date -Is) eval rc=$?" >> $LOG
fi
W2=$(( $(left) - 900 ))
if (( W2 > 3600 )); then ARM=w SEG=91 CHAIN=0 MILESTONE=64 WALL=$W2 NO_EVAL_SUBMIT=1 bash $S/local_a6000_segment.sh >> $ROOT/logs/local-w-s91.log 2>&1; echo "$(date -Is) seg91 rc=$?" >> $LOG; fi
echo "$(date -Is) done" >> $LOG
