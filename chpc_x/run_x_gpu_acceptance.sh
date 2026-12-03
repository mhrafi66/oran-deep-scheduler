#!/usr/bin/env bash
# Bounded, resumable X acceptance inside ONE GPU allocation (DEVICE=cpu for a wiring test). v2.
# Every step skips work already committed in RUN, so re-running the same command after a stop resumes.
#   RUN               run directory (required, absolute)       DEVICE   cuda:0 (default) | cpu
#   COHORTS           training cohorts per run (default 18 = three 6-cohort gate blocks)
#   REPLICATES        behavior-seed offsets, each a separate replicate of every arm (default "0 1 2")
#   CANDIDATE_CONFIG  candidate config in this source (default temporal/X_credit.json = C, cell-immediate credit with the
#                     native per-cohort update; predeclared for the confirmatory GPU run on 2026-11-23, x_repair2/TRACKER.md)
#   REFERENCE_CONFIG  previous native learner (A) in this source (default temporal/X_native.json)
#   ABLATIONS         extra arms NAME=config, reported, not part of the verdict
#                     (default "B=temporal/X_gated_pilot.json D=temporal/X_credit_pooled.json"; "" disables)
#   EXTRA_SEEDS       never-used replication seeds checked by chpc_x/x_extra_split.py in addition to the predeclared
#                     splits (default empty; the submit script passes "25790023 25791032 25792041 25793050")
#   STEPS             subset of: preflight smoke first_update resume train eval accept (default: all, in order)
# Exit status (also the Slurm job state): 0 = engineering complete AND scientific PASS; 3 = scientific FAIL;
# 2 = incomplete or mismatched evidence; 4 = an engineering step failed (logs, checkpoints, units and ACCEPTANCE.json are
# kept); 0 with "NOT EVALUATED" only when STEPS excludes accept. ENGINEERING_STATUS.json records every step.
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"; SRC="$(dirname "$HERE")"
: "${RUN:?set RUN to an absolute run directory}"; DEVICE="${DEVICE:-cuda:0}"; COHORTS="${COHORTS:-18}"
REPLICATES="${REPLICATES:-0 1 2}"; REPLICATES="${REPLICATES//[:,]/ }"
STEPS="${STEPS:-preflight smoke first_update resume train eval accept}"
CANDIDATE_CONFIG="${CANDIDATE_CONFIG:-temporal/X_credit.json}"; REFERENCE_CONFIG="${REFERENCE_CONFIG:-temporal/X_native.json}"
ABLATIONS="${ABLATIONS-B=temporal/X_gated_pilot.json D=temporal/X_credit_pooled.json}"; ABLATIONS="${ABLATIONS//[:,]/ }"
SEEDS="22490017 22491026 22492035 22493044 23590019 23591028 24690017 24691026"
EXTRA_SEEDS="${EXTRA_SEEDS:-}"; EXTRA_SEEDS="${EXTRA_SEEDS//[:,]/ }"
PY="${PYTHON:-python}"; export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$RUN/status"; LOG="$RUN/acceptance.log"; exec > >(tee -a "$LOG") 2>&1
want() { [[ " $STEPS " == *" $1 "* ]]; }
ENG_FAIL=0
# step NAME CMD...: run, record exit status, never abort the remaining steps (their inputs may be complete).
step() { local name="$1"; shift; local t0; t0="$(date -u +%FT%TZ)"; "$@"; local rc=$?
  printf '{"step": "%s", "exit": %d, "started": "%s", "finished": "%s"}\n' "$name" "$rc" "$t0" "$(date -u +%FT%TZ)" >> "$RUN/status/steps.jsonl"
  if [ "$rc" -ne 0 ]; then ENG_FAIL=1; echo "ENGINEERING_STEP_FAILED $name exit=$rc"; fi; return 0; }
fp() { "$PY" -I -c "import sys; sys.path[:0]=['$1/src']
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint; print(source_fingerprint('$1'))"; }
echo "== X acceptance v2 $(date -u +%FT%TZ) host=$(hostname) device=$DEVICE cohorts=$COHORTS replicates=[$REPLICATES]"
echo "candidate=$CANDIDATE_CONFIG reference=$REFERENCE_CONFIG ablations=[$ABLATIONS] extra_seeds=[$EXTRA_SEEDS]"
CAND_FP="$(fp "$SRC")"; echo "source $CAND_FP (SOURCE_SHA256 $(cat "$SRC/SOURCE_SHA256"))"
[ "$CAND_FP" = "$(cat "$SRC/SOURCE_SHA256")" ] || { echo "source fingerprint mismatch: refusing to run" >&2; exit 2; }
for c in "$CANDIDATE_CONFIG" "$REFERENCE_CONFIG" $(for x in $ABLATIONS; do echo "${x#*=}"; done); do
  [ -f "$SRC/configs/$c" ] || { echo "missing config $c" >&2; exit 2; }; echo "config $c $(sha256sum "$SRC/configs/$c" | cut -c1-64)"; done
TRAIN="$SRC/scripts/x_replicate_train.py"; EV="$SRC/scripts/x_eval_unit.py"
train_arm() { local dir="$1" cfg="$2" b="$3"
  "$PY" "$TRAIN" --source "$SRC" --config "$cfg" --run-dir "$RUN/train/$dir" --cohorts "$COHORTS" --behavior-seed-offset "$b" --device "$DEVICE"; }
eval_arm() { local dir="$1" cfg="$2" ck="$3" weights="$4" s="$5" m="$6"
  [ -f "$RUN/eval/$dir/$s-$m.json" ] && return 0
  "$PY" "$EV" --source "$SRC" --config "$cfg" --checkpoint "$ck" --weights "$weights" --seed "$s" --mode "$m" --device "$DEVICE" \
    --out "$RUN/eval/$dir/$s-$m.json"; }
if want preflight; then
  preflight() { "$PY" "$SRC/scripts/run_phase4_integrated.py" --config "$SRC/configs/$CANDIDATE_CONFIG" --preflight > "$RUN/preflight.json"; }
  step preflight preflight
  "$PY" -c "import torch,sionna; print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.version.cuda,'sionna',sionna.__version__)"
fi
if want smoke; then [ -f "$RUN/smoke/gpu_smoke.json" ] || step smoke "$PY" "$HERE/x_gpu_smoke.py" --device "$DEVICE" --out "$RUN/smoke"; fi
if want first_update; then
  step first_update "$PY" "$HERE/x_first_update_replicates.py" --device "$DEVICE" --out "$RUN/first_update/device-init"
  step first_update_summary "$PY" "$HERE/x_first_update_replicates.py" --summarize --out "$RUN/first_update/device-init"
  if [ "$DEVICE" != cpu ] && [ -f "$RUN/smoke/cpu_initial.pt" ]; then
    step first_update_cpu_matched "$PY" "$HERE/x_first_update_replicates.py" --device "$DEVICE" --initial "$RUN/smoke/cpu_initial.pt" --cpu-sampling --out "$RUN/first_update/cpu-matched"
    step first_update_cpu_matched_summary "$PY" "$HERE/x_first_update_replicates.py" --summarize --out "$RUN/first_update/cpu-matched"
  fi
fi
if want resume; then [ -f "$RUN/resume/resume_check.json" ] || step resume "$PY" "$HERE/x_gate_resume_check.py" \
  --config "$CANDIDATE_CONFIG" --cohorts 12 --interrupt-after 8 --device "$DEVICE" --out "$RUN/resume"; fi
if want train; then
  for b in $REPLICATES; do
    step "train_cand_b$b" train_arm "cand_b$b" "$CANDIDATE_CONFIG" "$b"
    step "train_ref_b$b" train_arm "ref_b$b" "$REFERENCE_CONFIG" "$b"
    for x in $ABLATIONS; do step "train_abl${x%%=*}_b$b" train_arm "abl${x%%=*}_b$b" "${x#*=}" "$b"; done
  done
fi
if want eval; then
  first="$(echo $REPLICATES | cut -d' ' -f1)"
  for s in $SEEDS $EXTRA_SEEDS; do
    [ -f "$RUN/eval/PF/$s-PF.json" ] || step "eval_PF_$s" "$PY" "$EV" --source "$SRC" --weights PF --seed "$s" --device "$DEVICE" --out "$RUN/eval/PF/$s-PF.json"
    for m in greedy sampled; do
      step "eval_initial_$s-$m" eval_arm initial "$CANDIDATE_CONFIG" "$RUN/train/cand_b$first/checkpoint.pt" initial "$s" "$m"
      for b in $REPLICATES; do
        step "eval_cand_b$b-$s-$m" eval_arm "candidate_b$b" "$CANDIDATE_CONFIG" "$RUN/train/cand_b$b/checkpoint.pt" trained "$s" "$m"
        step "eval_ref_b$b-$s-$m" eval_arm "reference_b$b" "$REFERENCE_CONFIG" "$RUN/train/ref_b$b/checkpoint.pt" trained "$s" "$m"
        for x in $ABLATIONS; do
          step "eval_abl${x%%=*}_b$b-$s-$m" eval_arm "ablation${x%%=*}_b$b" "${x#*=}" "$RUN/train/abl${x%%=*}_b$b/checkpoint.pt" trained "$s" "$m"
        done
      done
    done
  done
  step summarize "$PY" "$HERE/summarize_x_replicates.py" "$RUN"
fi
SCI="NOT EVALUATED"; SCI_RC=0
if want accept; then
  A="$RUN/acceptance"; rm -rf "$A/units"; mkdir -p "$A/units"
  for d in initial PF; do [ -d "$RUN/eval/$d" ] && cp -r "$RUN/eval/$d" "$A/units/$d"; done
  REPS=""
  for b in $REPLICATES; do REPS="$REPS b$b"
    [ -d "$RUN/eval/candidate_b$b" ] && cp -r "$RUN/eval/candidate_b$b" "$A/units/candidate_b$b"
    [ -d "$RUN/eval/reference_b$b" ] && cp -r "$RUN/eval/reference_b$b" "$A/units/reference_b$b"
  done
  find "$A/units" -name '*.trace.jsonl.gz' -delete
  step bindings "$PY" "$HERE/make_bindings.py" --train-root "$RUN/train" --replicates $REPS --candidate-prefix cand_ \
    --reference-prefix ref_ --candidate-source "$SRC" --reference-source "$SRC" --resume "$RUN/resume/resume_check.json" \
    --device "$DEVICE" --out "$A/bindings.json"
  ( cd "$SRC" && "$PY" scripts/scientific_phase4_x.py --root "$A" --device "$DEVICE" ); SCI_RC=$?
  if [ -n "$EXTRA_SEEDS" ]; then
    "$PY" "$HERE/x_extra_split.py" --eval "$A/units" --replicates $REPS --seeds $EXTRA_SEEDS --out "$A/EXTRA_SPLIT.json"; XRC=$?
    echo "EXTRA_SPLIT_EXIT $XRC"
    if [ $SCI_RC -eq 2 ] || [ $XRC -eq 2 ]; then SCI_RC=2; elif [ $SCI_RC -eq 0 ] && [ $XRC -ne 0 ]; then SCI_RC=$XRC; fi
  fi
  case $SCI_RC in 0) SCI=PASS;; 3) SCI="FAIL (scientific criteria)";; 2) SCI="FAIL (incomplete or mismatched evidence)";;
    *) SCI="FAIL (acceptance tool error $SCI_RC)"; ENG_FAIL=1;; esac
fi
"$PY" - "$RUN" "$ENG_FAIL" "$SCI" "$SCI_RC" <<'PYEOF'
import json, sys, pathlib
run, eng, sci, rc = pathlib.Path(sys.argv[1]), sys.argv[2] == '1', sys.argv[3], int(sys.argv[4])
steps = [json.loads(l) for l in (run / 'status' / 'steps.jsonl').read_text().splitlines()] if (run / 'status' / 'steps.jsonl').exists() else []
(run / 'ENGINEERING_STATUS.json').write_text(json.dumps(dict(engineering_complete=not eng, failed_steps=[s for s in steps if s['exit']],
    steps=steps, scientific_acceptance=sci, scientific_exit=rc,
    note='engineering completion is NOT scientific acceptance; see acceptance/ACCEPTANCE.json'), indent=1))
PYEOF
echo "ENGINEERING: $([ $ENG_FAIL -eq 0 ] && echo complete || echo 'FAILED (see ENGINEERING_STATUS.json)')"
echo "SCIENTIFIC_ACCEPTANCE: $SCI (exit $SCI_RC)"
echo "== done $(date -u +%FT%TZ)"
if [ $ENG_FAIL -ne 0 ]; then exit 4; fi
exit $SCI_RC
