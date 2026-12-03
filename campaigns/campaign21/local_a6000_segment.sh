#!/bin/bash
#SBATCH --account=soc-gpu-np
#SBATCH --partition=soc-gpu-np
#SBATCH --gres=gpu:a6000:1
#SBATCH --nodelist=notch368
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/scratch/general/vast/u1472438/oran-campaign21-a6000-20261129/logs/%x-%j.log
# A6000 (notch368, SoC-owned, non-preemptible) SEPARATE run, fresh from cohort 0. One 3-hour segment of one arm of the pooled 21-active-cell campaign. One writer per arm directory (enforced by flock).
# Exit 0 only after >=1 newly committed, saved cohort (or the 64-cohort milestone already reached). Nonzero exits stop the
# afterok chain: 3 hardware/runtime mismatch, 4 lock held, 6 existing output, 7 zero progress, 8 cohort/verify failure.
set -euo pipefail
: "${ARM:?}"; : "${SEG:?}"
MILESTONE=${MILESTONE:-64}
W=$HOME/ORAN_Campaign21_20261129; ROOT=/scratch/general/vast/u1472438/oran-campaign21-a6000-20261129
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ORAN_RT_CRITIC_IMPL ORAN_RT_CIR_CACHE ORAN_W_ACTOR_IMPL ORAN_W_VMPO_IMPL ORAN_RWT_TEACHER_IMPL || true
case "$ARM" in
  r|t) SRC=$W/src_rt; CFG=$SRC/configs/rwt/fullscale/${ARM}_21cells_40ue_18prb_512cohorts.json
       export ORAN_RWT_TEACHER_IMPL=graph ORAN_RT_CRITIC_IMPL=${RT_CRITIC_MODE:-exact} ORAN_RT_CIR_CACHE=768 ;;
  w)   SRC=$W/src_w; CFG=$SRC/configs/rwt/fullscale/w_21cells_40ue_18prb_512cohorts.json
       export ORAN_RWT_TEACHER_IMPL=graph ORAN_W_ACTOR_IMPL=exact_fast ORAN_W_VMPO_IMPL=cached ;;
  xa)  SRC=$W/src_x; CFGREL=campaign21/X_A_21cells_40ue_18prb.json; CFG=$SRC/configs/$CFGREL; export ORAN_RT_CRITIC_IMPL=graph ;;
  xc)  SRC=$W/src_x; CFGREL=campaign21/X_C_21cells_40ue_18prb.json; CFG=$SRC/configs/$CFGREL ;;
  *) echo "bad ARM $ARM" >&2; exit 2 ;;
esac
A=$ROOT/$ARM; mkdir -p "$A"; exec 9>"$A/.writer.lock"; flock -n 9 || { echo "another writer holds $A" >&2; exit 4; }
[[ ! -f "$A/STOP" ]] || { echo "STOP file present: $(cat $A/STOP)"; exit 10; }
fail() { echo "$(date -Is) seg=$SEG job=$SLURM_JOB_ID rc=$1 $2" > "$A/STOP"; echo "DETERMINISTIC STOP: $2" >&2; exit $1; }
# rolling chain, queued FIRST so a preemption at any later point still leaves a successor (afterany; the successor
# re-derives durable state, honours STOP, and exits at MILESTONE_DONE without queuing another)
if [[ "${CHAIN:-0}" == 1 && ! -f "$A/MILESTONE_DONE" ]]; then
  nxt=$(env $(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /") sbatch --parsable --job-name=c21a6-$ARM-s$((SEG+1)) --dependency=afterany:$SLURM_JOB_ID \
        --export=ALL,ARM=$ARM,SEG=$((SEG+1)),CHAIN=1,MILESTONE=$MILESTONE,RT_CRITIC_MODE=${RT_CRITIC_MODE:-exact} "$W/scripts/campaign21_a6000_segment.slurm")
  echo -e "$((SEG+1))\t$nxt\tqueued_by\t$SLURM_JOB_ID" >> "$A/queue.tsv"; echo "queued successor segment $((SEG+1)) job $nxt"
fi
SEGDIR=$A/segment-$SEG; [[ ! -e "$SEGDIR" ]] || { echo "existing $SEGDIR" >&2; exit 6; }
MAN=$A/manifests; mkdir -p "$MAN"
export PYTHONPATH="$SRC/src:$SRC/scripts:$SRC"
cd "$SRC"
echo "ARM=$ARM SEG=$SEG job=$SLURM_JOB_ID node=$(hostname) src=$SRC cfg=$CFG start=$(date -Is)"
CMP=(); [[ -f "$A/hardware.json" ]] && CMP=(--compare "$A/hardware.json")
$PY $W/scripts/env_manifest.py --source "$SRC" --config "$CFG" --out "$MAN/segment-$SEG.env.json" "${CMP[@]}" || fail $? "manifest/hardware check failed"
[[ -f "$A/hardware.json" ]] || cp "$MAN/segment-$SEG.env.json" "$A/hardware.json"
# zero-progress guard: durable count at this start vs. two segment-starts ago
startc=$($PY - "$A" "$SRC" <<'PYD'
import json, sys
from pathlib import Path
A = Path(sys.argv[1]); best = 0
for p in A.glob('segment-*/latest.json'):
    d = json.loads(p.read_text()); best = max(best, d['completed']) if Path(d['checkpoint']).is_file() else best
ck = A / 'run' / 'checkpoint.pt'
if ck.is_file():
    sys.path.insert(0, sys.argv[2] + '/src'); import torch
    from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
    best = unpack(torch.load(ck, map_location='cpu', weights_only=False))['next_cohort']
print(best)
PYD
)
echo -e "$SEG\t$SLURM_JOB_ID\t$(date -Is)\t$startc" >> "$A/starts.tsv"
if (( $(wc -l < "$A/starts.tsv") >= 3 )); then
  two_back=$(tail -3 "$A/starts.tsv" | head -1 | cut -f4)
  # Preemption by the node owner (PreemptMode=CANCEL) is infrastructure, not a deterministic error: only segments that were
  # not PREEMPTED count toward the zero-progress stop. A hard cap of 60 segments per arm bounds any loop.
  prev_jobs=$(tail -3 "$A/starts.tsv" | head -2 | cut -f2 | paste -sd,)
  npre=$(sacct -n -X -j "$prev_jobs" -o State%20 2>/dev/null | grep -c PREEMPTED || true)
  (( $(wc -l < "$A/starts.tsv") <= 60 )) || fail 7 "segment cap (60) reached at $startc"
  (( startc > two_back || npre > 0 )) || fail 7 "two consecutive non-preempted segments without durable progress (stuck at $startc)"
fi
budget() { echo $(( ${WALL:-14400} - SECONDS - 300 )); }     # SECONDS counts from script start (~job start)
rc=0; pid=; trap '[[ -n "$pid" ]] && kill -USR1 $pid 2>/dev/null; STOP=1' USR1 TERM; STOP=0
# Preserve milestone checkpoints read-only (0, 128, 256, 1024 fresh TTIs) and trigger matched evaluations at 128/256.
preserve() {
  mkdir -p "$A/milestones"
  local m src tgt
  for m in 0 8 16 64; do
    tgt=$A/milestones/tti_$(printf %04d $((16*m))).pt; [[ -f "$tgt" ]] && continue; src=
    if [[ "$ARM" =~ ^(r|t|w)$ ]]; then
      for l in "$A"/segment-*/latest.json "$SEGDIR/latest.json"; do [[ -f "$l" ]] || continue
        c=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['completed'])" "$l"); d=$(dirname "$l")
        (( c >= m )) && [[ -f "$d/cohort_$(printf %03d $m).pt" ]] && src=$d/cohort_$(printf %03d $m).pt && break
      done
      (( m == 0 )) && [[ -z "$src" && -f "$A/segment-0/cohort_000.pt" ]] && src=$A/segment-0/cohort_000.pt
    else
      [[ -f "$HIST/cohort_$(printf %03d $m).pt" ]] && src=$HIST/cohort_$(printf %03d $m).pt
      (( m == 0 )) && [[ -f "$RUN/steps/initial.pt" ]] && src=$RUN/steps/initial.pt
    fi
    [[ -n "$src" ]] || continue
    cp -p "$src" "$tgt.tmp" && mv "$tgt.tmp" "$tgt" && chmod a-w "$tgt" && sha256sum "$tgt" >> "$A/milestones/SHA256SUMS" && echo "PRESERVED $tgt <- $src"
    if (( m == 8 || m == 16 || m == 64 )) && [[ ! -f "$A/milestones/eval_$m.job" ]]; then
      [[ -n "${NO_EVAL_SUBMIT:-}" ]] && { echo "EVAL left to local driver m=$m"; continue; }
      env $(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /") sbatch --parsable --job-name=c21-eval-$ARM-$((16*m)) \
        --export=ALL,ARM=$ARM,M=$m "$W/scripts/campaign21_a6000_eval.slurm" > "$A/milestones/eval_$m.job" && echo "EVAL QUEUED m=$m job $(cat $A/milestones/eval_$m.job)"
    fi
  done
}
runwait() { "$@" & pid=$!; while kill -0 $pid 2>/dev/null; do wait $pid && rc=0 || rc=$?; done; pid=; return $rc; }
if [[ "$ARM" =~ ^(r|t|w)$ ]]; then
  read -r completed ck < <($PY - "$A" <<'PYC'
import json, sys
from pathlib import Path
best = (0, '')
for p in Path(sys.argv[1]).glob('segment-*/latest.json'):
    d = json.loads(p.read_text())
    if Path(d['checkpoint']).is_file() and d['completed'] > best[0]: best = (d['completed'], d['checkpoint'])
print(best[0], best[1] or '-')
PYC
)
  echo "previous durable cohorts=$completed checkpoint=$ck"
  if (( completed >= MILESTONE )); then echo "MILESTONE REACHED ($completed cohorts)"; touch "$A/MILESTONE_DONE"; exit 0; fi
  RES=(); [[ "$ck" != "-" ]] && RES=(--resume "$ck")
  # run_rwt_pilot creates --output itself and refuses an existing directory
  export CAMPAIGN_SOURCE=$SRC
  ( while sleep 60; do preserve || true; done ) & poller=$!
  rc=0; runwait $PY -u $W/scripts/timed_rwt.py --config "$CFG" --output "$SEGDIR" --device cuda:0 \
      --seconds "$(budget)" --safety-seconds 600 --max-cohorts-this-invocation $(( MILESTONE - completed )) "${RES[@]}" || rc=$?
  kill $poller 2>/dev/null || true; preserve || true
  now=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['completed'])" "$SEGDIR/latest.json" 2>/dev/null || echo "$completed")
  echo "python rc=$rc durable cohorts $completed -> $now end=$(date -Is)"
  ROOT=$ROOT $PY $W/scripts/interim_report.py > /dev/null 2>&1 || true
  (( now > completed )) || exit 7
  (( rc == 0 )) || exit 8
  exit 0
fi
# X arms: one persistent run dir (single writer); one fresh process per cohort = strict reload of the native checkpoint
RUN=$A/run; HIST=$A/history; mkdir -p "$HIST" "$SEGDIR"
done_n() { [[ -f "$RUN/checkpoint.pt" ]] && $PY -c "
import sys,torch;sys.path.insert(0,'$SRC/src')
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
print(unpack(torch.load('$RUN/checkpoint.pt',map_location='cpu',weights_only=False))['next_cohort'])" || echo 0; }
completed=$(done_n); start=$completed; echo "previous durable cohorts=$completed"
if (( completed >= MILESTONE )); then echo "MILESTONE REACHED ($completed cohorts)"; touch "$A/MILESTONE_DONE"; exit 0; fi
EST=${FIRST_COHORT_EST:-1800}; maxinv=0
while (( completed < MILESTONE && STOP == 0 )); do
  need=$(( maxinv > 0 ? maxinv * 3 / 2 + 120 : EST ))
  (( $(budget) > need )) || { echo "stop: budget $(budget)s < next-cohort estimate ${need}s"; break; }
  t0=$SECONDS; rc=0
  runwait $PY -u $W/scripts/timed_x.py --source "$SRC" --config "$CFGREL" --run-dir "$RUN" --cohorts $(( completed + 1 )) \
      --behavior-seed-offset 0 --device cuda:0 --save-steps >> "$SEGDIR/train.log" 2>&1 || rc=$?
  dt=$(( SECONDS - t0 )); (( dt > maxinv )) && maxinv=$dt
  new=$(done_n)
  if (( rc != 0 || new != completed + 1 )); then echo "cohort invocation failed rc=$rc next_cohort=$new"; break; fi
  cp -p "$RUN/checkpoint.pt" "$HIST/cohort_$(printf %03d $new).pt"
  echo "$(date -Is) cohort $completed committed in ${dt}s (fresh process), durable=$new" | tee -a "$SEGDIR/segment.log"
  completed=$new; preserve || true
done
echo "durable cohorts $start -> $completed end=$(date -Is)"
ROOT=$ROOT $PY $W/scripts/interim_report.py > /dev/null 2>&1 || true
(( completed > start )) || exit 7
(( rc == 0 )) || exit 8
exit 0
