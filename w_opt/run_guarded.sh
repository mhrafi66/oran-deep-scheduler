#!/bin/bash
# run_guarded.sh <log> <cmd...> : production-like env, RSS watchdog (30 GB; job limit 80 GB), peak RSS logged.
LOG=$1; shift
cd ~/ORAN_W_Training_Optimization
S=~/ORAN_W_Training_Optimization
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ORAN_RWT_TEACHER_IMPL=${ORAN_RWT_TEACHER_IMPL:-graph}

export PYTHONPATH="$S/src:$S/tests/rl:$S/tests/portfolio:$S/tests/simulator:$S/scripts"
echo "=== $(date +%T) $*" >> $LOG
"$@" >> $LOG 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do
  rss=$(ps -o rss= -p $pid 2>/dev/null); rss=${rss:-0}; [ "$rss" -gt "$peak" ] && peak=$rss
  if [ "$rss" -gt 31457280 ]; then echo "WATCHDOG KILL rss=${rss}kB" >> $LOG; kill $pid; fi
  sleep 2
done
wait $pid; echo "EXIT=$? peak_rss_GB=$(awk "BEGIN{print $peak/1048576}") $(date +%T)" >> $LOG
