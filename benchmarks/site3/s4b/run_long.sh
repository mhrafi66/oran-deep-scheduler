#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
OUTD=site_bench/runs/s4b/long_seed60
for ARM in adapt frozen; do
  $PY site_bench/s4b/closed_loop.py --arm $ARM --mode accelerated --out $OUTD --indices 60,61,62,63 --p-pre 0.35 --p-post 0.60 --shift-at 1 > site_bench/runs/s4b/long_$ARM.log 2>&1 &
done
wait; echo "LONG DONE $(date +%T)"
