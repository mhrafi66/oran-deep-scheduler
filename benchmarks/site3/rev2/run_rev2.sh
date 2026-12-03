#!/bin/bash
# Stage 3f revision: clean sequential measurements (boundaries 1-4) on an otherwise idle GPU.
set -u
cd ~/ORAN_Site3_Deployment_Benchmark
PY=~/miniconda3/envs/oran_scheduler/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
SP=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad
FX=$SP/site3_fixture; FB=$SP/site3_fixture_block; OBS=$FX/actor_obs.pt
R=site_bench/runs/rev2; mkdir -p $R
while pgrep -f "python -u capture_site[.]py" >/dev/null; do sleep 20; done
echo "START $(date +%T)"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
# 1. pure actor
for c in "X reference sampled" "X reference greedy" "X fast greedy" "X graph greedy" "R reference greedy" "R fast greedy" "R graph greedy"; do
  set -- $c; echo "[actor $c] $(date +%T)"
  $PY site_bench/rev2/actor_timer.py --arch $1 --impl $2 --mode $3 --obs $OBS --out $R/actor_$1_$2_$3.json --reps 30 --slot-reps 20 2>&1 | grep -vi warn | tail -1
done
# 2. full scheduler (primary totals, then attribution runs)
for c in "X reference sampled" "X reference greedy" "X graph greedy" "R reference greedy" "R graph greedy"; do
  set -- $c; echo "[e2e $c] $(date +%T)"
  $PY site_bench/rev2/e2e_site.py --arch $1 --actor $2 --mode $3 --fixture $FX --out $R/e2e_$1_$2_$3.json --reps 3 2>&1 | grep -vi warn | tail -1
  $PY site_bench/rev2/e2e_site.py --arch $1 --actor $2 --mode $3 --fixture $FX --out $R/e2e_$1_$2_$3_attr.json --reps 2 --attribute 2>&1 | grep -vi warn | tail -1
done
for A in X R; do echo "[e2e $A graph shared] $(date +%T)"
  $PY site_bench/rev2/e2e_site.py --arch $A --actor graph --mode greedy --share-report --fixture $FX --out $R/e2e_${A}_graph_greedy_shared.json --reps 3 2>&1 | grep -vi warn | tail -1
  $PY site_bench/rev2/e2e_site.py --arch $A --actor graph --mode greedy --share-report --attribute --fixture $FX --out $R/e2e_${A}_graph_greedy_shared_attr.json --reps 2 2>&1 | grep -vi warn | tail -1
done
# 4. learner batch curve
echo "[learn window] $(date +%T)"; $PY site_bench/rev2/learn_batch.py --fixtures $FX --config window --out $R/learn_window_16.json 2>&1 | grep -vi warn | tail -1 | cut -c1-600
for K in 2 4 16; do echo "[learn block $K] $(date +%T)"
  $PY site_bench/rev2/learn_batch.py --fixtures $FX $FB --config block --block $K --out $R/learn_block_$K.json 2>&1 | grep -vi warn | tail -1 | cut -c1-600
done
# 3. Sionna
echo "[sionna replay 18] $(date +%T)"; $PY site_bench/rev2/sionna_time.py --mode replay --prbs 18 --fixture $FX --ttis 16 --out $R/sionna_replay_18prb.json 2>&1 | grep -vi warn | tail -1 | cut -c1-900
echo "[sionna policy 18] $(date +%T)"; timeout 1200 $PY site_bench/rev2/sionna_time.py --mode policy --prbs 18 --fixture $FX --ttis 4 --out $R/sionna_policy_18prb.json 2>&1 | grep -vi warn | tail -1 | cut -c1-900
echo "[sionna policy 273] $(date +%T)"; timeout 2400 $PY site_bench/rev2/sionna_time.py --mode policy --prbs 273 --fixture $FX --ttis 4 --out $R/sionna_policy_273prb.json 2>&1 | grep -vi warn | tail -3 | cut -c1-900
# 5. contention (X-C): scheduler alone, then scheduler + learner (16-slot window x2, 64-slot block x1)
echo "[C2 scheduler only] $(date +%T)"; $PY site_bench/rev2/concurrent2.py --fixture $FX --learner-fixtures $FX --no-learner --seconds 60 --out $R/C2_sched_only 2>&1 | grep -vi warn | tail -1 | cut -c1-1500
echo "[C2 window16 x2] $(date +%T)"; $PY site_bench/rev2/concurrent2.py --fixture $FX --learner-fixtures $FX --learner-config window --learner-runs 2 --out $R/C2_window16 2>&1 | grep -vi warn | tail -1 | cut -c1-1500
echo "[C2 block4 x1] $(date +%T)"; $PY site_bench/rev2/concurrent2.py --fixture $FX --learner-fixtures $FX $FB --learner-config block --learner-block 4 --learner-runs 1 --out $R/C2_block64 2>&1 | grep -vi warn | tail -1 | cut -c1-1500
# tests
echo "[tests] $(date +%T)"; $PY -m pytest -q -p no:cacheprovider tests/ 2>&1 | tail -5
echo "DONE $(date +%T)"
