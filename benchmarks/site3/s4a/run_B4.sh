#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
FX=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/site3_fixture; R=site_bench/runs/s4a
run(){ tag=$1; shift; echo "[$tag] $(date +%T)"; timeout 900 $PY site_bench/s4a/learn_parity.py --fixtures $FX --config window --warm "$@" --out $R/B_${tag}_$(date +%s).json --digests $R/B_${tag}_digests.json 2>&1 | grep -vi warn | grep '"config"' | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['impl'], 'total %.3f mand %.3f diag %.3f gpu %.0f sha %s'%(d['total_update_s'],d['mandatory_s'],d['diagnostic_s'],d['peak_gpu_MiB'],d['actor_sha256'][:12]))"; }
run E0_orig_a --grouped 0
run E1_nograd4_a --grouped 4 --nograd-only
run E2_all1 --grouped 1
run E2_all4 --grouped 4
run E0_orig_b --grouped 0
run E1_nograd4_b --grouped 4 --nograd-only
run E1_nograd2 --grouped 2 --nograd-only
echo "DONE $(date +%T)"
