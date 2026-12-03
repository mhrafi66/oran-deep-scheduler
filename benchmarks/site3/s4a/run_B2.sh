#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
FX=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/site3_fixture; R=site_bench/runs/s4a
for v in "--procs 3" "--grouped 0"; do n=$(echo $v | tr -d ' -'); echo "[learn window16 $v] $(date +%T)"
  timeout 900 $PY site_bench/s4a/learn_parity.py --fixtures $FX --config window $v --out $R/B_w16_${n}_$(date +%s).json --digests $R/B_w16_${n}_digests.json 2>&1 | grep -vi warn | tail -2 | cut -c1-400
done
echo "DONE $(date +%T)"
