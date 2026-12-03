#!/bin/bash
# Exclusive-GPU benchmarks. Memory watchdog: kill any run whose RSS exceeds 30 GB (job limit is 80 GB).
cd ~/ORAN_RWT_Teacher_Optimization
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 PYTHONPATH=src
PY=~/miniconda3/envs/oran_scheduler/bin/python
LOG=teacher_opt/results/benchmark_runs.log
run() {  # $1 tag, rest args
  tag=$1; shift
  echo "=== $tag $(date +%T) $*" >> $LOG
  $PY teacher_opt/benchmark.py "$@" > teacher_opt/results/benchmark_$tag.log 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2>/dev/null; do
    rss=$(ps -o rss= -p $pid 2>/dev/null || echo 0); rss=${rss:-0}; [ "$rss" -gt "$peak" ] && peak=$rss
    if [ "$rss" -gt 31457280 ]; then echo "WATCHDOG KILL rss=${rss}kB" >> $LOG; kill $pid; fi
    sleep 2
  done
  wait $pid; echo "exit=$? peak_rss_GB=$(awk "BEGIN{print $peak/1048576}")" >> $LOG
  grep -E '^t=' teacher_opt/results/benchmark_$tag.log >> $LOG
}
for a in R W T; do run ${a}_c15 --arch $a --cells 15 --ttis 16 --reps-ref 2 --reps-fast 3 --profile-tti -1; done
for a in R W T; do run ${a}_c3_profile --arch $a --cells 3 --ttis 1 --reps-ref 1 --reps-fast 2 --profile-tti 0; done
echo "ALL DONE $(date +%T)" >> $LOG
