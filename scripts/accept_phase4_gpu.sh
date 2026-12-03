#!/bin/bash
# Run within ONE allocated GPU, independently for a specified architecture.
set -euo pipefail
ARCH="${1:?Usage: bash scripts/accept_phase4_gpu.sh R-or-S-or-W-or-X-or-T output-directory}"
RUN_ROOT="${2:?Supply an unused output directory}"
case "$ARCH" in R|S|W|X|T) ;; *) echo 'P requires its calibrated causal backend; unsupported architecture' >&2; exit 2;; esac
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=4
python -c 'import torch,sionna; assert torch.cuda.is_available(); print(torch.__version__,sionna.__version__,torch.cuda.get_device_name(0))'
python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase4_round3_world.py
python -u scripts/run_phase4_integrated.py --config "configs/acceptance/$ARCH.json" --run-dir "$RUN_ROOT/continuous" --cohorts 3
python -u scripts/run_phase4_integrated.py --config "configs/acceptance/$ARCH.json" --run-dir "$RUN_ROOT/resumed" --cohorts 1
python -u scripts/run_phase4_integrated.py --config "configs/acceptance/$ARCH.json" --run-dir "$RUN_ROOT/resumed" --cohorts 3 --resume
python scripts/check_phase4_integrated_resume.py --continuous "$RUN_ROOT/continuous/checkpoint.pt" --resumed "$RUN_ROOT/resumed/checkpoint.pt"
python scripts/check_phase4_learning_acceptance.py "$RUN_ROOT/continuous/results.json"
python scripts/evaluate_phase4_integrated.py --config "configs/acceptance/$ARCH.json" --checkpoint "$RUN_ROOT/continuous/checkpoint.pt" --out "$RUN_ROOT/matched.json"
# Any zero-service greedy result exits nonzero; no unconditional PASS marker.
