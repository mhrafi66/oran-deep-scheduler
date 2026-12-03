#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 PYTHONPATH=src:tests/rl:tests/portfolio:tests/simulator:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest tests/rwt/test_contracts.py tests/portfolio/test_physical_returns.py tests/portfolio/test_physical_trajectory.py tests/portfolio/test_w_adaptive_vmpo.py tests/portfolio/test_w_physical_vmpo.py tests/portfolio/test_w_value_critic.py tests/portfolio/test_w_service_duals.py tests/portfolio/test_physical_bridge.py tests/portfolio/test_x_t_world.py tests/portfolio/test_learning_core.py tests/rl/test_phase6_r_prefix_ppo.py tests/rl/test_phase6_r_actor.py -q -rs
