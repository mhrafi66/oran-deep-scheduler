#!/usr/bin/env python3
"""v1.2: exact greedy-empty diagnosis on matched corrected Sionna worlds.

Read-only: never changes W action probabilities, allocations, checkpoint, or
optimizer. Each examined state is the public state actually visited by the
policy; rollout-dependent states can differ despite identical initial radio,
packet arrivals and simulator seed. The PF baseline is reported separately.
"""
from __future__ import annotations
import argparse, json, random, os, hashlib
from pathlib import Path
import numpy as np
import torch
from run_phase4_w_v11_matched_eval import validate_checkpoint,sha256_file
from run_phase4_w_constrained_cohorts import source_hash as v10_source_hash
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from run_phase6_r_competitive_eval import build_shared_radio
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_greedy_diagnostics import (
    WReadOnlyLogitRecorder,summarize_w_diagnostics)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scenarios',type=int,default=4)
    p.add_argument('--seed',type=int,default=None)
    args=p.parse_args()
    if not 1<=args.scenarios<=24:
        p.error('Bounded diagnostic accepts 1..24 scenarios')
    if args.out.exists():
        raise FileExistsError(f'Refusing overwrite: {args.out}')
    if not torch.cuda.is_available():
        raise RuntimeError('Active cuda:0 allocation required for matched physical diagnosis')
    device='cuda:0'
    torch.set_num_threads(4)
    ckpt=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    cfg=validate_checkpoint(ckpt,v10_source_hash())
    seed0=cfg['seed']+2_000_000 if args.seed is None else args.seed
    if seed0<0:
        raise ValueError('Nonnegative held-out seed required')
    torch.manual_seed(cfg['seed'] + ord('W'))
    initial=WWholeGroupActor().to(device).eval().requires_grad_(False)
    trained=WWholeGroupActor().to(device).eval().requires_grad_(False)
    trained.load_state_dict(ckpt['modules']['actor'],strict=True)
    prices=ckpt['service_dual_controller']['values'].detach().cpu().double()
    version=int(ckpt['service_dual_controller']['version'])
    results=[]
    for i in range(args.scenarios):
        seed=seed0+1009*i
        H,report,rates,power,noise=build_shared_radio(seed,cfg['active_cells'],device)
        policies={}
        for name,actor in (('W_initial',initial),('W_trained',trained)):
            # Distinct policy worlds; same physical scenario seed. RNGs reset
            # to ensure common exogenous random streams where possible.
            torch.manual_seed(seed+11003)
            random.seed(seed+11003)
            np.random.seed((seed+11003)%(2**32))
            with torch.no_grad(),WReadOnlyLogitRecorder(actor) as recorder:
                row=evaluate_portfolio(
                    arch='W',actor=actor,seed=seed,
                    active_cells=cfg['active_cells'],packet_bytes=cfg['packet_bytes'],
                    H=H,report=report,rates=rates,power=power,noise=noise,
                    greedy=True,record_evidence=True,
                    frozen_service_duals=prices,service_dual_version=version)
            policies[name]=dict(timely_bytes=int(row['timely_bytes']),
                assignments=int(row['scheduled_user_rbg_assignments']),
                native_decisions=int(row['physical_evidence']['recorded_actor_decisions']),
                logits=summarize_w_diagnostics(recorder.records))
            print('W_V12_DIAG_POLICY',json.dumps(dict(index=i,seed=seed,
                  policy=name,**policies[name]),sort_keys=True),flush=True)
        results.append(dict(index=i,seed=seed,policies=policies))
    report=dict(schema='W-v12-read-only-greedy-empty-diagnosis',
                checkpoint_sha256=sha256_file(args.checkpoint),
                v10_source_sha256=v10_source_hash(),
                config=dict(scenarios=args.scenarios,seed=seed0,
                            frozen_price_version=version),
                scenarios=results,
                qualification='Read-only bounded reduced PHY, not a new policy or a performance claim.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(args.out.suffix+'.tmp')
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,args.out)
    print('W_V12_GREEDY_DIAG_COMPLETE',json.dumps(dict(out=str(args.out),scenarios=len(results))),flush=True)

if __name__=='__main__':main()
