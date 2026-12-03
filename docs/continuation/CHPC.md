# Bounded CHPC acceptance

Use the extracted source directory and the existing CHPC environment with Sionna 2.0.1. The following shell function uses the account and partition recorded in the supplied CHPC scripts. Use the same numerical environment and GPU model throughout exact comparisons. Run the phases separately and preserve their exit statuses. Each launch has a Slurm walltime, an internal timeout and a fresh output directory. The shell wrapper verifies the checkout fingerprint. It refuses to overwrite results.

```bash
cd ORAN_PhaseIV_Engineering/SOURCE/oran-phase4-integrated
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export ORAN_SRC="$PWD"
export ORAN_RUNS="$(mktemp -d "$HOME/oran-phaseiv-bounded.XXXXXXXX")"
run_stage() {
    local phase="$1" wall="$2" tag="$3"
    shift 3
    srun --account=soc-gpu-np --partition=soc-gpu-np --nodes=1 --ntasks=1 \
        --gres=gpu:1 --cpus-per-task=4 --mem=80G --time="$wall" --export=ALL \
        bash "$ORAN_SRC/scripts/validate_phase4_continuation.sh" \
        "$phase" "$ORAN_RUNS/$tag" "$@" >"$ORAN_RUNS/$tag.log" 2>&1
}
run_stage tests 00:30:00 contracts
run_stage branch 00:40:00 p-branches
run_stage fullband 02:15:00 fullband
run_stage prefix 01:00:00 full-clock-prefix
```

Inspect the fullband trace and GPU memory/time series before running the longer, reduced-injection drain. A timed-out process supplies feasibility evidence and never supplies a passing closure.

```bash
run_stage drain 15:30:00 long-drain
```

The native-window check uses the new two-window, nonterminal generation checkpoint path. W is the representative first check. R, X and T exercise different construction records and S exercises host replay state. These commands do not repeat the baseline three-cohort reproducibility campaigns. S's small check stays in the 4,096-entry warm-fill phase. Its production cadence has a separate 4,128-transition clock regression. Testing 4,096 *real* entries followed by real MPO updates remains an independent resource gate.

```bash
run_stage native 03:20:00 native-W W
run_stage native 03:20:00 native-R R
run_stage native 03:20:00 native-X X
run_stage native 03:20:00 native-T T
run_stage native 03:20:00 native-S S
```

The production-shaped teacher is gated by CUDA calibration on the exact same checkout and configuration. A nonzero calibration exit leaves its diagnostic JSON and keeps teacher fitting blocked. Run P and transfer only after that gate passes. Each transfer arm uses matched held-out seeds excluded from training, forecast calibration and planner selection.

```bash
run_stage calibration 02:40:00 p-calibration && {
    cal="$ORAN_RUNS/p-calibration/calibration.json"
    run_stage native 03:20:00 native-P P "$cal" &&
    run_stage transfer 06:15:00 p-transfer "$cal"
}
```

If the local partition limit is shorter than the long-drain allocation above, submit each `profile_phase4_sustained.py --stage 528-drain` invocation from the wrapper in a separate allocation with the preceding immutable checkpoint as `--resume`. The exact segment lengths are 64, 64, 64, 64, 64, 64, 64, 64, 24. Preserve a consistent source, stack and GPU throughout. Package the JSONs, stdout/stderr, Slurm job IDs and accounting, device IDs, environment export and the corresponding source fingerprint for the independent auditor.

For the completed fullband run, recover the specific decoded UE IDs and their cell/class coverage. This command is an offline read of the existing evidence.

```bash
PYTHONPATH=src timeout 1m python verification/continuation/fullband_participation.py \
    "$ORAN_RUNS/fullband/resumed.json" >"$ORAN_RUNS/fullband-participation.json"
```
