#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
SP=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad; FX=$SP/site3_fixture; FB=$SP/site3_fixture_block; R=site_bench/runs/s4a
run(){ tag=$1; shift; echo "[$tag] $(date +%T)"; timeout 1200 $PY site_bench/s4a/learn_parity.py "$@" --out $R/B_${tag}.json --digests $R/B_${tag}_digests.json 2>&1 | grep -vi warn | grep '"config"' | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['impl'], 'slots', d['unique_site_slots_in_update'], 'total %.3f mand %.3f diag %.3f gpu %.0f slots/s %.3f sha %s'%(d['total_update_s'],d['mandatory_s'],d['diagnostic_s'],d['peak_gpu_MiB'],d['unique_site_slots_per_s'],d['actor_sha256'][:12]), d['prefetch_stats'])"; }
run P_w16_orig --fixtures $FX --config window --warm --grouped 0
run P_w16_pf2 --fixtures $FX --config window --warm --prefetch 2
run P_w16_pf3 --fixtures $FX --config window --warm --prefetch 3
run P_b64_orig --fixtures $FX $FB --config block --block 4 --warm --grouped 0
run P_b64_pf2 --fixtures $FX $FB --config block --block 4 --warm --prefetch 2
echo "DONE $(date +%T)"
