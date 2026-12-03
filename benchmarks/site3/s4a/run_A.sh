#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
FX=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/site3_fixture; R=site_bench/runs/s4a
for A in X R; do
  echo "[$A before] $(date +%T)"
  $PY site_bench/s4a/e2e_fast.py --arch $A --actor graph --mode greedy --share-report --fixture $FX --out $R/A_${A}_before.json --reps 5 --save-plans $FX/plans_${A}_before.pt 2>&1 | grep -vi warn | tail -1
  $PY site_bench/s4a/e2e_fast.py --arch $A --actor graph --mode greedy --share-report --attribute --fixture $FX --out $R/A_${A}_before_attr.json --reps 2 2>&1 | grep -vi warn | tail -1
  echo "[$A after] $(date +%T)"
  $PY site_bench/s4a/e2e_fast.py --arch $A --actor graph --mode greedy --site-report --fast-freeze --fixture $FX --out $R/A_${A}_after.json --reps 5 --save-plans $FX/plans_${A}_after.pt 2>&1 | grep -vi warn | tail -1
  $PY site_bench/s4a/e2e_fast.py --arch $A --actor graph --mode greedy --site-report --fast-freeze --attribute --fixture $FX --out $R/A_${A}_after_attr.json --reps 2 2>&1 | grep -vi warn | tail -1
done
echo "DONE $(date +%T)"
