#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
FX=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/site3_fixture; R=site_bench/runs/s4a
for v in "procs 3" "grouped 0" "procs 3" "grouped 0"; do set -- $v; echo "[MPS window16 --$1 $2] $(date +%T)"
  timeout 900 $PY site_bench/s4a/learn_parity.py --fixtures $FX --config window --$1 $2 --warm --out $R/B_w16_mps_$1$2_$(date +%s).json --digests $R/B_w16_mps_$1$2_digests.json 2>&1 | grep -vi warn | grep '"config"' | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['impl'], 'total %.2f mand %.2f diag %.2f warm %s gpu %.0f sha %s'%(d['total_update_s'],d['mandatory_s'],d['diagnostic_s'],d['warmup_s_excluded'],d['peak_gpu_MiB'],d['actor_sha256'][:12]))"
done
echo "DONE $(date +%T)"
