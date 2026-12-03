# Reproducing the local engineering checks

Run in the extracted source directory using Python 3.12, PyTorch CPU 2.13.0 and Sionna 2.0.1. The full dependency fingerprint and deterministic settings used in this session are in `EVIDENCE/current-cpu/environment.json`.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/acceptance:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
out="$(mktemp -d)"
python -m pytest -q tests/acceptance tests/portfolio/test_p_finalists_contract.py \
    tests/portfolio/test_p_temporal_repro.py tests/portfolio/test_integrated_v2.py \
    tests/portfolio/test_w_service_duals.py tests/portfolio/test_w_adaptive_vmpo.py
python verification/continuation/check_full_p_iteration.py >"$out/p-full-iteration.json"
python verification/continuation/check_p_distillation.py >"$out/p-distillation.json"
python verification/continuation/check_measured_duals.py >"$out/c6.json"
python scripts/benchmark_phase4_p_branches.py --device cpu --out "$out/branches.json"
python scripts/profile_phase4_sustained.py --stage cpu-diagnostic --steps 10 --out "$out/direct.json"
python scripts/profile_phase4_sustained.py --stage cpu-diagnostic --steps 3 --save "$out/t3.pt" --out "$out/parent.json"
python scripts/profile_phase4_sustained.py --stage cpu-diagnostic --steps 7 --resume "$out/t3.pt" --compare "$out/direct.json" --out "$out/resumed.json"
```

The 2,048-barrier test uses a controlled score table and small differentiable modules. It traverses the real capture, teacher ranking, distillation, frozen bootstrap and optimization loops. The separate two-root check exercises the actual P student/critic on real physical student frames, with controlled teacher scores. Neither diagnostic produces a deployable calibrated checkpoint.

For whole-episode forecast shards, the merger exits 2 on insufficient or weak evidence and still writes the metrics. A single shard is diagnostic only.

```bash
for i in 0 1; do
    python scripts/run_phase4_p_calibration.py --config configs/diagnostic/P.json \
        --device cpu --episodes 1 --episode-offset "$i" --boundaries 3 --out "$out/cal-$i.json"
done
python scripts/merge_phase4_p_calibration.py --out "$out/calibration.json" "$out/cal-0.json" "$out/cal-1.json"
```

Run the following for a native-window checkpoint comparison on CPU. Each invocation starts a separate process. The reduced diagnostic exercises the new partial-cohort boundary. S remains in warm fill.

```bash
# From SOURCE/oran-phase4-integrated, use the exact configurations in the archive.
for a in R S W X T; do
    args=(--config "../../EVIDENCE/current-cpu/check-$a/config.json" --steps 2 --device cpu)
    python scripts/run_phase4_native_window.py "${args[@]}" --iterations 2 --out "$out/$a-direct"
    python scripts/run_phase4_native_window.py "${args[@]}" --out "$out/$a-parent"
    python scripts/run_phase4_native_window.py "${args[@]}" --resume "$out/$a-parent/native.pt" --out "$out/$a-resumed"
    python scripts/check_phase4_native_resume.py "$out/$a-direct/native.pt" "$out/$a-resumed/native.pt"
done
```

The controlled-score P native checkpoint comparison runs direct, parent and resumed generations in separate CPU processes and compares every state field. It does not issue a calibration certificate or leave a deployable model.

```bash
python verification/continuation/check_p_window_resume.py >"$out/p-resume.json"
```
