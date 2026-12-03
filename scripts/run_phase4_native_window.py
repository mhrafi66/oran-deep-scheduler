"""Bounded validation of the same windowed native update path; no full-scale launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from oran_scheduler.rl.portfolio.campaign_contract import validate_config,source_fingerprint,atomic_json
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.native_runtime import NativeRuntime
from oran_scheduler.rl.portfolio.checkpoint_v2 import runtime_contract
from oran_scheduler.rl.portfolio.p_calibration import verify_calibration
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.repro_trace import digest
from run_phase4_portfolio_world_smoke import ACTORS


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    ap.add_argument('--steps',type=int,required=True,choices=range(2,17))
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--calibration',type=Path)
    ap.add_argument('--iterations',type=int,default=1,choices=(1,2))
    args=ap.parse_args()
    c=validate_config(json.loads(args.config.read_text()))
    if c['mode']!='acceptance' or 'temporal' not in c:raise ValueError('Bounded temporal validation only')
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    arch=c['architecture']
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','1')))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    bootstrap(c['seed'],arch)
    source=source_fingerprint(Path(__file__).resolve().parents[1])
    cal=None
    if arch=='P':
        if args.calibration is None:raise ValueError('P requires calibration')
        e=json.loads(args.calibration.read_text())
        verify_calibration(e,c,args.device,source,runtime_contract())
        cal=hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    learner=IndependentLearner(arch,ACTORS[arch]().to(args.device),c)
    rt=NativeRuntime(learner,source,calibration_sha=cal,window=args.steps,labels=2)
    if args.resume:rt.load(args.resume)
    elif arch in ('S','P'):
        from oran_scheduler.rl.portfolio.s_teacher import warm_start
        atomic_json(args.out/'demonstrations.json',warm_start(learner,rt.duals.snapshot()))
    reports=[]
    for _ in range(args.iterations):
        reports.append(rt.iteration())
    rt.save(args.out/'native.pt')
    state=torch.load(args.out/'native.pt',weights_only=True,map_location='cpu')
    atomic_json(args.out/'results.json',dict(source=source,architecture=arch,reports=reports,
        scientific_state=digest(state),world_ttis=learner.world_ttis,full_scale_authorized=False))


if __name__=='__main__':main()
