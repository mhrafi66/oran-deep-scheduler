#!/usr/bin/env bash
# Run inside an allocated RTX 6000 Ada GPU job using the audited Sionna environment.
set -euo pipefail
phase=${1:?choose tests, branch, fullband, prefix, drain, native, calibration or transfer}
out=${2:?fresh absolute output directory}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root/src:$root/scripts:$root/tests/acceptance:$root/tests/portfolio:$root/tests/rl:$root/tests/simulator"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
mkdir "$out"
src=$(python -c "from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint;print(source_fingerprint('.'))")
test "$src" = "$(cat SOURCE_SHA256)"
python -c "import torch,sionna.phy; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))" | tee "$out/runtime.txt"
prof=(python scripts/profile_phase4_sustained.py)
native=(python scripts/run_phase4_native_window.py)
case "$phase" in
 tests) timeout 25m python -m pytest -q tests/acceptance tests/portfolio/test_p_finalists_contract.py | tee "$out/tests.log" ;;
 branch) timeout 35m python scripts/benchmark_phase4_p_branches.py --device cuda:0 --out "$out/branch.json" ;;
 fullband)
    timeout 55m "${prof[@]}" --stage fullband --steps 18 --out "$out/uninterrupted.json"
    timeout 25m "${prof[@]}" --stage fullband --steps 5 --save "$out/boundary.pt" --out "$out/parent.json"
    timeout 45m "${prof[@]}" --stage fullband --steps 13 --resume "$out/boundary.pt" --compare "$out/uninterrupted.json" --out "$out/resumed.json" ;;
 prefix) timeout 50m "${prof[@]}" --stage full-clock-prefix --steps 8 --save "$out/tti8.pt" --out "$out/prefix.json" ;;
 drain)
    # 8 injection + 528 drain. Nine isolated, capped process segments.
    past=0
    for n in 64 64 64 64 64 64 64 64 24; do
        next=$((past+n))
        cmd=("${prof[@]}" --stage 528-drain --steps "$n" --out "$out/tti-$next.json")
        if ((past>0)); then cmd+=(--resume "$out/tti-$past.pt"); fi
        if ((next<536)); then cmd+=(--save "$out/tti-$next.pt"); fi
        timeout 100m "${cmd[@]}"
        past=$next
    done ;;
 native)
    a=${3:?specify architecture R S W X P T}
    args=(--config "configs/temporal/$a.json" --steps 4)
    if [[ "$a" == P ]]; then args+=(--calibration "${4:?source-matched passing calibration}"); fi
    timeout 80m "${native[@]}" "${args[@]}" --iterations 2 --out "$out/direct"
    timeout 50m "${native[@]}" "${args[@]}" --out "$out/parent"
    timeout 50m "${native[@]}" "${args[@]}" --resume "$out/parent/native.pt" --out "$out/resumed"
    timeout 10m python scripts/check_phase4_native_resume.py "$out/direct/native.pt" "$out/resumed/native.pt" | tee "$out/comparison.txt" ;;
 calibration)
    timeout 150m python scripts/run_phase4_p_calibration.py --config configs/temporal/P.json --episodes 4 --boundaries 5 --out "$out/calibration.json" ;;
 transfer)
    cal=${3:?source-matched passing CUDA calibration}
    timeout 180m python scripts/run_phase4_integrated.py --config configs/temporal/P.json --calibration "$cal" --cohorts 1 --run-dir "$out/pilot"
    timeout 180m python scripts/audit_phase4_p_predictions.py --config configs/temporal/P.json --checkpoint "$out/pilot/checkpoint.pt" --calibration "$cal" --episodes 2 --out "$out/transfer.json" ;;
 *) exit 64 ;;
esac
