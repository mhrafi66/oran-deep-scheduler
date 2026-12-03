#!/bin/bash
# Every 4.5 min: for each arm, if no c21-<arm>-s* job is PENDING/RUNNING and the arm has no STOP / MILESTONE_DONE,
# submit the next segment immediately (rtx6000, same checks, R/T exact). Also logs every preemption seen. One instance only.
ROOT=/scratch/general/vast/u1472438/oran-campaign21-20261129; S=$HOME/ORAN_Campaign21_20261129/scripts; LOG=$ROOT/watchdog.log
exec 8>$ROOT/.watchdog.lock; flock -n 8 || { echo "watchdog already running"; exit 1; }
seen=$ROOT/.watchdog.seen; touch $seen
while true; do
  now=$(date -Is)
  sacct -u $USER -S 2026-11-29T13:00 -X -n -P -o JobID,JobName,State | grep "^.*|c21-" | grep -E "PREEMPTED|NODE_FAIL|TIMEOUT|FAILED" | while IFS='|' read -r id name st; do
    grep -qx "$id" $seen || { echo "$now $name $id $st" >> $LOG; echo "$id" >> $seen; }; done
  for a in r t w xa xc; do
    [[ -f $ROOT/$a/STOP ]] && { echo "$now $a STOP present: $(cat $ROOT/$a/STOP) - not resubmitting" >> $LOG; continue; }
    [[ -f $ROOT/$a/MILESTONE_DONE ]] && continue
    if ! squeue --me -h -t PD,R,CF -o "%j" | grep -q "^c21-$a-s"; then
      n=0; while [ -e $ROOT/$a/segment-$n ] || grep -q "^$n	" $ROOT/$a/starts.tsv 2>/dev/null || grep -q "^$n	" $ROOT/$a/queue.tsv 2>/dev/null; do n=$((n+1)); done
      j=$(sbatch --parsable --job-name=c21-$a-s$n --export=ALL,ARM=$a,SEG=$n,CHAIN=1,RT_CRITIC_MODE=exact,FIRST_COHORT_EST=900 $S/campaign21_segment.slurm 2>&1)
      echo "$now $a had NO queued/running job -> resubmitted seg$n job $j" >> $LOG
    fi
  done
  echo "$now check ok: $(squeue --me -h -o '%j:%T' | grep c21 | tr '\n' ' ')" >> $LOG
  sleep 270
done
