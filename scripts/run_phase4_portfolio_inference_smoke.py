#!/usr/bin/env python3
"""One corrected 21-BS coupled PHY smoke of S/W/P vs reported-CSI SU-PF.

DEVELOPMENT ACCEPTANCE ONLY: untrained/random actors, fixed 3 active sectors.
No checkpoint is trained. All actors have an inference-only R ABI adapter;
NaN R likelihood fields prevent accidental R PPO training. Neither X nor T
is represented as a fully integrated architecture here.

Requires CHPC with installed Sionna 2.0.1 and allocated cuda:0.
Run with PYTHONPATH="$PWD/src:$PWD/scripts:$PWD".
"""
import argparse
import json
import os
from pathlib import Path
import torch
from oran_scheduler.rl.portfolio.inference import PortfolioInferenceAdapter
from run_phase6_r_competitive_eval import build_shared_radio, evaluate_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architectures',nargs='+',choices=['S','W','P'],default=['S'])
    p.add_argument('--seed',type=int,default=20490017)
    p.add_argument('--active-cells',type=int,choices=[2,3],default=3)
    p.add_argument('--packet-bytes',type=int,choices=[64,128,256],default=64)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cuda:0'],default='cuda:0')
    args=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Run on a Slurm-allocated GPU; never use login-node CPU')
    if args.out.exists():
        raise FileExistsError('Refusing to overwrite existing evidence file')
    torch.set_num_threads(min(4,int(os.environ.get('OMP_NUM_THREADS','4'))))
    device=args.device
    H,report,rates,power,noise=build_shared_radio(args.seed,args.active_cells,device)
    rows=[]
    with torch.no_grad():
        pf=evaluate_policy(name='SU_PF_reported',actor=None,seed=args.seed,
            active_cells=args.active_cells,packet_bytes=args.packet_bytes,
            H=H,report=report,rates=rates,power=power,noise=noise,
            serve_tail=True,align_grant_re=True,zero_prices=True)
        rows.append(pf)
        for arch in args.architectures:
            torch.manual_seed(args.seed+ord(arch))
            actor=PortfolioInferenceAdapter(arch).to(device).eval()
            row=evaluate_policy(name=f'{arch}_random_untrained_greedy',actor=actor,
                seed=args.seed,active_cells=args.active_cells,
                packet_bytes=args.packet_bytes,H=H,report=report,rates=rates,
                power=power,noise=noise,serve_tail=True,
                align_grant_re=True,zero_prices=True)
            rows.append(row)
            del actor
    ref=pf['offered_bytes']
    assert ref>0
    assert all(r['offered_bytes']==ref for r in rows)
    assert all(r['offered_bytes']==r['timely_bytes']+r['failed_bytes'] for r in rows)
    output={'schema':'portfolio-corrected-inference-smoke-v1',
            'untrained_random_actors':True,'physical_seed':args.seed,
            'active_cells':args.active_cells,'packet_bytes':args.packet_bytes,
            'results':rows}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print('PORTFOLIO_CORRECTED_PHY_SMOKE_COMPLETE',json.dumps({
        'out':str(args.out),'policies':[(r['policy'],r['timely_bytes'],r['offered_bytes']) for r in rows]
    }))


if __name__=='__main__':
    main()
