#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
FX=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/site3_fixture; R=site_bench/runs/s4a
while pgrep -f "s4a/run_A[.]sh" >/dev/null; do sleep 5; done
echo "[X after rerun] $(date +%T)"
$PY site_bench/s4a/e2e_fast.py --arch X --actor graph --mode greedy --site-report --fast-freeze --fixture $FX --out $R/A_X_after.json --reps 5 --save-plans $FX/plans_X_after.pt 2>&1 | grep -vi warn | tail -1
$PY site_bench/s4a/e2e_fast.py --arch X --actor graph --mode greedy --site-report --fast-freeze --attribute --fixture $FX --out $R/A_X_after_attr.json --reps 2 2>&1 | grep -vi warn | tail -1
for impl in 0 4 0 4; do echo "[learn window16 grouped=$impl] $(date +%T)"
  $PY site_bench/s4a/learn_parity.py --fixtures $FX --config window --grouped $impl --out $R/B_w16_g${impl}_$(date +%s).json --digests $R/B_w16_g${impl}_digests.json 2>&1 | grep -vi warn | tail -1 | cut -c1-500
done
echo "DONE $(date +%T)"
