#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python; export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
SP=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad; FX=$SP/site3_fixture; FB=$SP/site3_fixture_block; R=site_bench/runs/s4a
for v in "orig --grouped 0" "pf2 --prefetch 2"; do set -- $v; t=$1; shift; echo "[b256 $t] $(date +%T)"
  $PY site_bench/s4a/learn_parity.py --fixtures $FX $FB --config block --block 16 --warm "$@" --out $R/B_P_b256_$t.json --digests $R/B_P_b256_${t}_digests.json 2>&1 | grep -vi warn | grep '"config"' | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['impl'],'slots',d['unique_site_slots_in_update'],'total %.2f mand %.2f diag %.2f gpu %.0f slots/s %.3f sha %s'%(d['total_update_s'],d['mandatory_s'],d['diagnostic_s'],d['peak_gpu_MiB'],d['unique_site_slots_per_s'],d['actor_sha256'][:12]))"
done
$PY site_bench/s4a/compare_learn.py $R/B_P_b256_orig_digests.json $R/B_P_b256_pf2_digests.json | python3 -c "import sys,json; d=json.load(sys.stdin); print({k:d[k] for k in ('replay_calls','replay_outputs_identical_multiset','gradients_before_clip_identical','ppo_reports_identical','weights_identical','optimizer_state_identical','rng_cpu_identical','rng_cuda_identical')})"
echo "DONE $(date +%T)"
