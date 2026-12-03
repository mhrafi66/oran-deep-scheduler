#!/usr/bin/env python3
"""Bounded real-Sionna integration, one complete small cohort per requested arm."""
import argparse,sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--architecture',choices=['R','W','T'],required=True)
p.add_argument('--device',default='cuda:0');p.add_argument('--output',type=Path,required=True)
p.add_argument('--teacher',choices=['SU-PF','MU-PF']);p.add_argument('--update',action='store_true')
a=p.parse_args();os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.rl.portfolio.rwt.runtime import make_actor
from oran_scheduler.rl.portfolio.rwt.learner import RWTLearner
from oran_scheduler.rl.portfolio.rwt.collection import collect
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
bootstrap(29111903,a.architecture)
cfg=json.loads((ROOT/f'configs/rwt/pilots/{a.architecture.lower()}_pf_temporal_pilot.json').read_text());cfg['epochs']=1
actor=make_actor(a.architecture,a.device);learner=RWTLearner(a.architecture,actor,cfg)
protocol=TemporalProtocol(active_cells=1,users=12 if a.architecture=='T' else 2,injection=2,deadline=4,
    ack_delay=1,report_age=0,report_period=1,missing=0.,speed_kmh=0.,packet_bytes=64,arrival_probability=1.)
prices=torch.full((21,43),.1,dtype=torch.float64)
data=collect(a.architecture,actor,protocol,seed=29111903,layout_seed=29111903,prices=prices,
    device=a.device,teacher=a.teacher,origin='teacher_demonstration_data' if a.teacher else 'actor_on_policy_rollout_data')
row=dict(source_sha256=source_fingerprint(ROOT),metrics=data.metrics)
if a.update:
    row['update']=learner.imitate(data,factor=1.) if a.teacher else learner.actor_update(data,prices)
if a.output.exists():raise FileExistsError(a.output)
atomic_json(a.output,row)
print(json.dumps({k:v for k,v in data.metrics.items() if k in ('physical_ttis','offered_bytes','timely_bytes','failed_bytes','timely_packets','scheduled_transport_blocks')}))
