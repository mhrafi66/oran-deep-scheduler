#!/usr/bin/env python3
"""CHPC physical next-cohort equivalence check; extra simulation explicitly counted.

Runs direct two cohorts, split one cohort, then resumes exactly one cohort.
Use only on an allocated device. Does not submit jobs or overwrite histories.
"""
import argparse,json,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
a.output.mkdir(parents=True)
base=[sys.executable,str(ROOT/'scripts/run_rwt_pilot.py'),'--config',str(a.config.resolve()),'--device',a.device]
env=dict(os.environ,PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
for name,n,resume in [('direct',2,None),('split',1,None),('resumed',1,a.output/'split/cohort_001.pt')]:
    command=base+['--output',str(a.output/name),'--max-cohorts-this-invocation',str(n)]
    if resume:command+=['--resume',str(resume)]
    subprocess.run(command,check=True,env=env,cwd=ROOT)
import torch
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.repro_trace import digest
left=unpack(torch.load(a.output/'direct/cohort_002.pt',weights_only=True,map_location='cpu'))
right=unpack(torch.load(a.output/'resumed/cohort_002.pt',weights_only=True,map_location='cpu'))
fields=['contract','learner','curriculum','initial','initial_critic','prices','reports','teacher_ttis','rng']
checks={f:digest(left[f])==digest(right[f]) for f in fields}
report=dict(passed=all(checks.values()),checks=checks,
    extra_teacher_physical_ttis=2*left['teacher_ttis'],
    extra_main_physical_ttis=4*sum(json.loads(a.config.read_text())['temporal'][k] for k in ('injection','deadline','ack_delay')))
(a.output/'resume_comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if not report['passed']:raise SystemExit(1)
