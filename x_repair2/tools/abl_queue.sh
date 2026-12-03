#!/usr/bin/env bash
# CPU ablation queue (scratch). Usage: abl_queue.sh WORKER_JOBS...  each job "train:ARM:REP" | "resume" | "eval:SEED"
set -u
SRC=/home/claude/x2/frozen/oran-phase4-integrated; RUN=/home/claude/x2/runs/abl; COHORTS=${COHORTS:-18}
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
mkdir -p "$RUN/logs"
cfg() { python -c "import json;print(json.load(open('$RUN/arms.json'))['$1'])"; }
for job in "$@"; do
  IFS=: read -r kind a b <<< "$job"
  echo "$(date -u +%FT%TZ) START $job"
  case $kind in
    train) python /home/claude/x2/scratch/memo_run.py $SRC $SRC/scripts/x_replicate_train.py --config "$(cfg $a)" \
             --run-dir "$RUN/train/${a}_b$b" --cohorts $COHORTS --behavior-seed-offset $b > "$RUN/logs/train_${a}_b$b.log" 2>&1 ;;
    resume) X_TRAIN_LAUNCHER="/home/claude/x2/scratch/memo_run.py $SRC" python $SRC/chpc_x/x_gate_resume_check.py --source $SRC --config "$(cfg D)" \
             --cohorts 12 --interrupt-after 8 --device cpu --out "$RUN/resume" > "$RUN/logs/resume.log" 2>&1 ;;
    eval) python /home/claude/x2/scratch/abl_eval.py $SRC $RUN $a > "$RUN/logs/eval_$a.log" 2>&1 ;;
  esac
  echo "$(date -u +%FT%TZ) END $job exit=$?"
done
