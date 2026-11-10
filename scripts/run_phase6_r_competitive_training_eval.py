#!/usr/bin/env python3
"""Read-only matched holdout: pre-competition R, competitive-trained R, SU-PF.

Requires an independently completed competitive PPO checkpoint.  All policies
run under the same 21-BS coupled Sionna PHY/seed/traffic sample.  Does not
mislabel reported-CSI SU-PF as Nokia paper's full MU-MIMO PF-Greedy baseline.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch

import run_phase6_r_competitive_eval as competition
from oran_scheduler.rl.phase6_r_actor import RRelationalActor
from oran_scheduler.rl.phase6_r_iterative_training import FORMAT


def read_states(reference: Path, trained: Path, *, expected_seed: int):
    b = torch.load(reference, weights_only=True, map_location='cpu')
    t = torch.load(trained, weights_only=True, map_location='cpu')
    if b.get('format') != FORMAT or b.get('completed') != 30 or b.get('seed') != 20261110:
        raise ValueError('Expected frozen 5E2 baseline')
    if t.get('format') != FORMAT or t.get('completed', 0) < 2 or t.get('seed') != expected_seed:
        raise ValueError('Expected verified multiuser competitive training checkpoint')
    return b['actor'], t['actor'], t['completed']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenarios',type=int,default=12)
    ap.add_argument('--seed',type=int,default=20290101)
    ap.add_argument('--training-seed',type=int,default=20271190)
    ap.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--reference',type=Path,
        default=Path.home()/'ORAN_PhaseVI_R_5E2_campaign/latest.pt')
    ap.add_argument('--trained',type=Path,
        default=Path.home()/'ORAN_R_Competitive_Training_3cell/latest.pt')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if args.scenarios<1 or args.seed<0 or args.training_seed<0:
        raise ValueError('Invalid scenario count or seed')
    if (args.seed-args.training_seed)%1009==0:
        raise ValueError('Held-out seed series overlaps training seed series')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU allocation is required')
    torch.cuda.set_device(0); torch.set_num_threads(4)
    torch.empty(1,device='cuda:0')
    bp=args.reference.expanduser().resolve(); tp=args.trained.expanduser().resolve()
    states0,states1,completed=read_states(bp,tp,expected_seed=args.training_seed)
    hashes=dict(reference=competition.sha(bp),trained=competition.sha(tp))
    actor=RRelationalActor().to('cuda:0').eval()
    out=args.out_dir.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    results=out/'scenario_results.jsonl';rows=[]
    if results.exists():
        if not args.resume:
            raise FileExistsError('Pass --resume to append; will never overwrite results')
        rows=[json.loads(x) for x in results.read_text().splitlines() if x.strip()]
    if len(rows)>args.scenarios:
        raise ValueError('Saved campaign has more scenarios than requested')
    for i,r in enumerate(rows):
        if any((r['index']!=i, r['seed']!=args.seed+1009*i,
                r['active_cells']!=args.active_cells,
                r['checkpoint_sha256']!=hashes, r['trained_updates']!=completed)):
            raise ValueError('Resume mismatch: scenario, checkpoint or training steps')
    for i in range(len(rows),args.scenarios):
        seed=args.seed+1009*i
        packet_bytes=(64,128,256)[i%3]
        print('R_COMPETITIVE_TRAINED_HOLDOUT_START',i,seed,packet_bytes,flush=True)
        with torch.no_grad():
            H,report,rates,power,noise=competition.build_shared_radio(seed,args.active_cells,'cuda:0')
            outcomes={}
            for name,state in [('pre_competition_R',states0),
                               ('competitive_trained_R',states1),
                               ('SU_PF_reported',None)]:
                if state is not None:
                    actor.load_state_dict(state,strict=True)
                    policy=actor.eval()
                else:
                    policy=None
                outcomes[name]=competition.evaluate_policy(
                    name=name,actor=policy,seed=seed,active_cells=args.active_cells,
                    packet_bytes=packet_bytes,H=H,report=report,rates=rates,power=power,noise=noise)
                print('R_COMPETITIVE_TRAINED_HOLDOUT_POLICY',i,name,
                      {'timely_bytes':outcomes[name]['timely_bytes'],
                       'fingerprint':outcomes[name]['action_fingerprint_sha256']},flush=True)
            del H,report,rates
        gc.collect();torch.cuda.empty_cache()
        r=dict(index=i,seed=seed,active_cells=args.active_cells,
               trained_updates=completed,packet_bytes=packet_bytes,
               checkpoint_sha256=hashes,policies=outcomes)
        with results.open('a') as f:
            f.write(json.dumps(r,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        rows.append(r)
    summary={}
    for name in ('pre_competition_R','competitive_trained_R','SU_PF_reported'):
        offered=sum(r['policies'][name]['offered_bytes'] for r in rows)
        timely=sum(r['policies'][name]['timely_bytes'] for r in rows)
        summary[name]=dict(offered_bytes=offered,timely_bytes=timely,
                           delivery_fraction=timely/offered)
    distinct=sum(r['policies']['pre_competition_R']['action_fingerprint_sha256']!=
                 r['policies']['competitive_trained_R']['action_fingerprint_sha256']
                 for r in rows)
    total=dict(scenarios=len(rows),trained_updates=completed,
               active_cells=args.active_cells,matched_action_fingerprint_differences=distinct,
               comparison='pre-competition R vs competitive PPO vs reported-CSI SU-PF (not Nokia PF-Greedy)',
               checkpoints=hashes, results=summary)
    tmp=out/'summary.json.partial';tmp.write_text(json.dumps(total,sort_keys=True,indent=2)+'\n')
    os.replace(tmp,out/'summary.json')
    if competition.sha(bp)!=hashes['reference'] or competition.sha(tp)!=hashes['trained']:
        raise RuntimeError('Checkpoint modified during read-only evaluation')
    print('R_COMPETITIVE_TRAINED_HOLDOUT_COMPLETE',json.dumps(total,sort_keys=True),flush=True)


if __name__=='__main__':
    main()
