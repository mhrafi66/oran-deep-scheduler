# Phase IV next engineering build: P contract/cost + 21-cell feasibility

This is an extension of `ORAN_PhaseIV_Repro_Repair_20261111` with corrected P.6 finalist retention, physical-score reuse, scenario-workload diagnostics and source-aware guards. It does **not** authorize expensive full-scale experiments or replace an independent final audit.

## Baseline provenance

Source fingerprint of the supplied reproducibility-repair source (before this build):

`189ed8a22349383b2c8dde36bac55e8d907d14df1eb3b282e6b1d9c9e81fc54a`

See `docs/ENGINEERING_NEXT_TRACKER.md` for source changes and outstanding engineering blockers.

## First, available CPU tests (no GPU)

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate oran_scheduler
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
python -m pytest -q tests/acceptance tests/portfolio/test_p_finalists_contract.py
python scripts/estimate_phase4_p_cost.py
python scripts/probe_phase4_combined_scale.py --stage 21cell-fullband --out /tmp/unused.json --preflight
```

The cost estimator is theoretical; GPU performance is unmeasured. `--preflight` does not import Sionna or run PHY.

## Staged real-Sionna feasibility only, inside allocated Notchpeak GPU shell

Choose a unique output path per stage; the script never overwrites evidence. Do not use the original canonical v1.3 repository. Run all three stages only if resources permit:

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
mkdir -p "$HOME/ORAN_COMBINED_SCALE"

# 21 active cells, one UE/cell, 18 PRBs; bounded walltime and no training
(timeout -k 30s 360s python -u scripts/probe_phase4_combined_scale.py \
  --stage 21cell-radio --out "$HOME/ORAN_COMBINED_SCALE/radio.json") \
  2>&1 | tee "$HOME/ORAN_COMBINED_SCALE/radio.log"

# Once the first stage passes, 21 active cells x 40 admitted UEs x 18 PRBs
(timeout -k 30s 600s python -u scripts/probe_phase4_combined_scale.py \
  --stage 21cell-pool --out "$HOME/ORAN_COMBINED_SCALE/pool.json") \
  2>&1 | tee "$HOME/ORAN_COMBINED_SCALE/pool.log"

# Explicit high-cost stage only after review of pool-stage memory and time:
(timeout -k 30s 900s python -u scripts/probe_phase4_combined_scale.py \
  --stage 21cell-fullband --acknowledge-heavy \
  --out "$HOME/ORAN_COMBINED_SCALE/fullband.json") \
  2>&1 | tee "$HOME/ORAN_COMBINED_SCALE/fullband.log"
```

When run from an ordinary VS Code shell, wrap in a Slurm job step (`srun --jobid="$JOBID" --overlap --ntasks=1 bash ...`) after verifying an active GPU allocation. Limit resource requests to actual available Notchpeak allocations. The command timeouts are **hard caps**, not promises about runtime. If a stage fails or times out, stop; preserve its log and SLURM accounting, do not relabel it as PASS. These three short probes do not exercise 4,624 TTIs or constitute full-size physical training acceptance.

## P causal planning warning

The existing P backend is **not scalable** at the spec's label-state count. The estimator counts every posterior and candidate replay (the old metric only counted the 16-TTI suffix). The new `fit_p` return includes `physical_history_replay_ttis` and `physical_reconstructions`. Fix causal hypothetical-world re-use before P full-iteration training, and validate against unmodified physical outcomes for multiple evaluation orders and independent scenario seeds.
