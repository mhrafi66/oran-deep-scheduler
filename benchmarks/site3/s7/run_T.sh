#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; PY=~/miniconda3/envs/oran_scheduler/bin/python
SP=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad
$PY site_bench/s7/prefix_local_bench.py --arch T --fixture $SP/s7_T_iso3.pt --collect --world 3 2>&1 | grep -vi warn | tail -1
for ARM in local padded isolate; do echo "[T $ARM] $(date +%T)"; $PY site_bench/s7/prefix_local_bench.py --arch T --fixture $SP/s7_T_iso3.pt --arm $ARM --out site_bench/runs/s7/T_${ARM}_iso3.json 2>&1 | grep -vi warn | grep -E '^\{|Error|Traceback' | tail -1 | cut -c1-200; done
echo "[T scramble] $(date +%T)"; $PY site_bench/s7/prefix_local_bench.py --arch T --fixture $SP/s7_T_iso3.pt --arm local --scramble --out site_bench/runs/s7/T_local_iso3_scrambled.json 2>&1 | grep -vi warn | grep -E '^\{|Error|Traceback' | tail -1 | cut -c1-200
echo "T DONE $(date +%T)"
