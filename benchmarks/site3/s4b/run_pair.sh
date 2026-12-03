#!/bin/bash
# Stage 4b accelerated smoke pair: both arms in parallel (independent processes, independent worlds); resumable per cohort.
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
OUTD=site_bench/runs/s4b/accel
for ARM in adapt frozen; do
  $PY site_bench/s4b/closed_loop.py --arm $ARM --mode accelerated --out $OUTD --indices 40,41,42 --p-pre 0.35 --p-post 0.60 --shift-at 1 > site_bench/runs/s4b/accel_$ARM.log 2>&1 &
done
wait; echo "PAIR DONE $(date +%T)"
