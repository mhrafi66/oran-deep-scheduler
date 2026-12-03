"""Fresh-process P continuation with controlled teacher scores; no physical calibration claim."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch
from check_p_distillation import FixedScores
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.native_runtime import NativeRuntime
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.repro_trace import digest


def arm(name,directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bootstrap(814,'P')
    c=json.loads(Path('configs/temporal/P.json').read_text())
    c['temporal'].update(users=4,injection=6,report_age=0,arrival_probability=1.)
    learner=IndependentLearner('P',PCausalStudent(),c)
    rt=NativeRuntime(learner,source_fingerprint('.'),calibration_sha='controlled-score-fixture',window=2,labels=2)
    if name=='resumed':rt.load(directory/'parent.pt')
    with patch('oran_scheduler.rl.portfolio.p_fit.PhysicalScenarioBackend',FixedScores):
        for i in range(2 if name=='direct' else 1):rt.iteration()
    rt.save(directory/(name+'.pt'))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=('parent','resumed','direct'))
    ap.add_argument('--directory',type=Path)
    a=ap.parse_args()
    if a.arm:
        arm(a.arm,a.directory)
        return
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for name in ('direct','parent','resumed'):
            subprocess.run([sys.executable,__file__,'--arm',name,'--directory',tmp],check=True)
        x=torch.load(d/'direct.pt',weights_only=True,map_location='cpu')
        y=torch.load(d/'resumed.pt',weights_only=True,map_location='cpu')
        for key in x:
            if digest(x[key])!=digest(y[key]):raise AssertionError(f'P continuation differed in {key}')
        print(json.dumps(dict(source=source_fingerprint('.'),controlled_teacher=True,
            complete_state=digest(x),world_ttis=4,windows=2,labels_per_window=2),indent=2))


if __name__=='__main__':main()
