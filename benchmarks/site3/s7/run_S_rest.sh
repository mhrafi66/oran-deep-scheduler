#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; PY=~/miniconda3/envs/oran_scheduler/bin/python
SP=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad
echo "[S local scramble] $(date +%T)"
ORAN_S_CRITIC_IMPL=reference ORAN_S_NOGRAD_REUSE=0 $PY site_bench/s7/s_local_bench.py --fixture $SP/s7s_fixture.pt --out site_bench/runs/s7s/S_local_scrambled.json --arm local --scramble 2>&1 | grep -vi warn | grep -E '^\{|Error|Traceback' | tail -1 | cut -c1-300
echo "[S padded graph+reuse] $(date +%T)"
ORAN_S_CRITIC_IMPL=graph ORAN_S_NOGRAD_REUSE=1 $PY site_bench/s7/s_local_bench.py --fixture $SP/s7s_fixture.pt --out site_bench/runs/s7s/S_padded_graph_reuse.json --arm padded 2>&1 | grep -vi warn | grep -E '^\{|Error|Traceback' | tail -1 | cut -c1-300
echo "S_REST DONE $(date +%T)"
