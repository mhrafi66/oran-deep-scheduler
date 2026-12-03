#!/bin/bash
# Status: queue, durable cohorts per arm (fresh TTIs = 16 x cohorts), last checkpoint, per-cohort wall/learner time.
ROOT=/scratch/general/vast/u1472438/oran-campaign21-20261129; PY=$HOME/miniconda3/envs/oran_scheduler/bin/python
squeue -u $USER -o "%.10i %.16j %.8T %.10M %.10L %.20R %b" | grep -E "JOBID|c21-"
$PY - "$ROOT" <<'P'
import json, sys, glob, statistics as st
from pathlib import Path
R = Path(sys.argv[1])
for arm in ('xc', 'xa', 'w', 'r', 't'):
    A = R / arm
    if not A.exists(): print(f'{arm}: not started'); continue
    rows = [json.loads(l) for f in sorted(A.glob('*/stage_timing.jsonl')) for l in open(f) if '"cohort"' in l]
    best, ck = 0, None
    for p in A.glob('segment-*/latest.json'):
        d = json.loads(p.read_text()); best, ck = max((best, ck), (d['completed'], d['checkpoint']))
    h = sorted(A.glob('history/cohort_*.pt'))
    if h: best, ck = int(h[-1].stem.split('_')[1]), str(h[-1])
    wall = [r.get('cohort_wall_s') for r in rows if r.get('cohort_wall_s')]; learn = [r.get('learner_s', r.get('learner_update_s')) for r in rows]
    stop = (A / 'STOP').read_text().strip() if (A / 'STOP').exists() else ''
    print(f"{arm}: durable cohorts {best}/64 = {16*best}/1024 fresh TTIs; last checkpoint {ck}; timed cohorts {len(rows)}"
          + (f"; median cohort wall {st.median(wall):.0f}s" if wall else '') + (f"; median learner {st.median([x for x in learn if x]):.0f}s" if any(learn) else '') + (f"  STOP: {stop}" if stop else ''))
P
$HOME/miniconda3/envs/oran_scheduler/bin/python $HOME/ORAN_Campaign21_20261129/scripts/interim_report.py > /dev/null 2>&1 || true
