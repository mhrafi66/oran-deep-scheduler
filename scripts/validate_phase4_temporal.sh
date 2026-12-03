#!/usr/bin/env bash
# Run from the engineering checkout inside a Slurm allocation.
set -Eeuo pipefail
root=${1:?Usage: bash scripts/validate_phase4_temporal.sh NEW_ABSOLUTE_OUTPUT [cold|shared|T|R|S|W|X|P|all]}
arm=${2:-all}
[[ "$root" = /* && ! -e "$root" ]] || { echo "Use a new absolute output directory" >&2; exit 64; }
case "$arm" in cold|shared|T|R|S|W|X|P|all) ;; *) exit 64;; esac
mkdir -p "$root"
exec > >(tee "$root/validation.log") 2>&1
trap 's=$?; echo "FAILED status=$s line=$LINENO command=$BASH_COMMAND" >&2; exit "$s"' ERR
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
: "${SLURM_JOB_ID:?Run the bounded checks inside a Notchpeak GPU allocation}"
python -c 'import torch,sionna; assert torch.cuda.is_available(); print(torch.__version__,sionna.__version__,torch.cuda.get_device_name(0))'
python -m pip freeze > "$root/pip-freeze.txt"
conda list --explicit > "$root/conda-explicit.txt"
nvidia-smi -q > "$root/nvidia-smi.txt"
python -m unittest discover -s tests/acceptance -p 'test_*.py' -v
if [[ "$arm" != shared ]]; then
  cold_arms=("$arm")
  if [[ "$arm" == all || "$arm" == cold ]]; then cold_arms=(R T W X S P); fi
  python -m pytest -q tests/portfolio/test_physical_rng_repair.py
  for a in "${cold_arms[@]}"; do
    python -u scripts/probe_phase4_cold_start.py --arch "$a" --out "$root/cold-$a"
  done
fi
[[ "$arm" != cold ]] || exit 0
if [[ "$arm" == all || "$arm" == shared ]]; then
  python -m pytest -q tests/portfolio tests/rl/test_phase6_r_actor.py tests/simulator/test_phase4_round3_world.py tests/simulator/test_phase4_causal_phy.py tests/simulator/test_phase4_causal_phy_sionna.py tests/simulator/test_phase4_coupled_phy.py tests/simulator/test_phase6_r_phy_bridge.py
  python scripts/phase4_ledger_horizon.py
  python scripts/probe_phase4_temporal.py --out "$root/fullband-40.json"
fi
[[ "$arm" != shared ]] || exit 0
arms=("$arm")
if [[ "$arm" == all ]]; then arms=(T R S W X P); fi
for a in "${arms[@]}"; do
  d="$root/$a"
  mkdir "$d"
  cfg="configs/temporal/$a.json"
  extra=()
  if [[ "$a" == P ]]; then
    python -u scripts/run_phase4_p_calibration.py --config "$cfg" --out "$d/calibration.json"
    extra=(--calibration "$d/calibration.json")
  fi
  python -u scripts/run_phase4_integrated.py --config "$cfg" --run-dir "$d/parent" --cohorts 1 "${extra[@]}"
  python -u scripts/branch_phase4_checkpoint.py --config "$cfg" --parent "$d/parent/checkpoint.pt" --out "$d/branches" "${extra[@]}"
  python -u scripts/run_phase4_integrated.py --config "$cfg" --run-dir "$d/continuous" --cohorts 3 "${extra[@]}"
  mkdir "$d/resumed"
  cp "$d/parent/checkpoint.pt" "$d/resumed/checkpoint.pt"
  cmp "$d/parent/checkpoint.pt" "$d/resumed/checkpoint.pt"
  python -u scripts/run_phase4_integrated.py --config "$cfg" --run-dir "$d/resumed" --cohorts 3 --resume "${extra[@]}"
  python scripts/check_phase4_exact_state.py --continuous "$d/continuous/checkpoint.pt" --resumed "$d/resumed/checkpoint.pt" --expected-cohorts 3
  python scripts/check_phase4_learning_acceptance.py "$d/continuous/results.json"
  python -u scripts/evaluate_phase4_integrated.py --config "$cfg" --checkpoint "$d/continuous/checkpoint.pt" --out "$d/matched.json" "${extra[@]}"
  if [[ "$a" == P ]]; then
    python -u scripts/audit_phase4_p_predictions.py --config "$cfg" --checkpoint "$d/continuous/checkpoint.pt" --calibration "$d/calibration.json" --out "$d/predictions.json"
  fi
done
