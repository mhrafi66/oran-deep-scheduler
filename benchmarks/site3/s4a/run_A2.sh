#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
FX=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/site3_fixture; R=site_bench/runs/s4a
for A in X R; do echo "[$A nosync] $(date +%T)"
  $PY site_bench/s4a/e2e_fast.py --arch $A --actor graph --mode greedy --site-report --fast-freeze --nosync --fixture $FX --out $R/A_${A}_nosync.json --reps 5 --save-plans $FX/plans_${A}_nosync.pt 2>&1 | grep -vi warn | tail -1 | cut -c1-250
  $PY site_bench/s4a/e2e_fast.py --arch $A --actor graph --mode greedy --site-report --fast-freeze --nosync --attribute --fixture $FX --out $R/A_${A}_nosync_attr.json --reps 2 2>&1 | grep -vi warn | tail -1 | cut -c1-80
done
$PY site_bench/s4a/compare_plans.py $FX $R nosync 2>&1 | grep -vi warn | grep -E '"(cells|allocation_digests_equal|all|busy|empty|harq_retry|missing_csi_public_beam)"'
echo "DONE $(date +%T)"
