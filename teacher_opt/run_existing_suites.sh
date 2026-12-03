#!/bin/bash
# Existing teacher / SDS / RWT / R / W / T suites on the frozen tree and on the working tree (no bytecode, no cache).
PY=~/miniconda3/envs/oran_scheduler/bin/python; OUT=~/ORAN_RWT_Teacher_Optimization/teacher_opt/results/existing_suites; mkdir -p $OUT
SUITES="tests/rwt/test_contracts.py tests/rwt/test_cuda.py tests/schedulers/test_pf_greedy_sds.py tests/schedulers/test_classical_runtime_backend.py \
tests/rl/test_ppo_greedy_search.py tests/rl/test_ppo_pf_expert.py tests/rl/test_phase6_r*.py tests/portfolio/test_physical_bridge.py \
tests/portfolio/test_replay_learning.py tests/portfolio/test_inference.py tests/portfolio/test_initial_portfolio.py \
tests/portfolio/test_integrated_v2.py tests/portfolio/test_learning_core.py tests/portfolio/test_physical_trajectory.py \
tests/portfolio/test_w_adaptive_vmpo.py tests/portfolio/test_w_physical_vmpo.py tests/portfolio/test_x_t_world.py"
for tree in frozen working; do
  if [ $tree = frozen ]; then ROOT=~/ORAN_RWT_15Cell_LongRun_20261119; else ROOT=~/ORAN_RWT_Teacher_Optimization; fi
  cd $ROOT; FILES=$(ls $SUITES 2>/dev/null | sort -u | tr '\n' ' ')
  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:$(find tests -type d -not -path '*__pycache__*' | tr '\n' ':') \
  timeout 3000 $PY -m pytest -p no:cacheprovider -q -rfE -W ignore --basetemp=$OUT/tmp_$tree $FILES > $OUT/pytest_$tree.txt 2>&1
  echo "$tree exit=$? :: $(tail -1 $OUT/pytest_$tree.txt)"
done
