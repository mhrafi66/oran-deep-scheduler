#!/usr/bin/env python3
"""v1.2 X: ONE native goal/bundle/residual real-ACK PPO actor acceptance.

This is NOT full X training: explicit zero-prefix critic, zero service prices,
no repeated cohorts or learned pre-prefix value, and no matched performance
claims. No temperature/KL V-MPO: X uses PPO on its 16 native components.
"""
from __future__ import annotations
import argparse,os,json,copy,random,math
from pathlib import Path
import numpy as np
import torch
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from run_phase6_r_competitive_eval import build_shared_radio
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.x_physical_ppo import (
    make_x_physical_ppo_batch,x_physical_ppo_actor_step)
from oran_scheduler.rl.portfolio.physical_returns import (
    completed_cohort_targets,assert_original_packet_reward_reconciles)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20490017)
    p.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    p.add_argument('--packet-bytes',type=int,choices=(64,128,256),default=64)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('X real physical PPO requires allocated cuda:0')
    if a.out.exists() or a.out.with_suffix('.pt').exists():
        raise FileExistsError('Refusing to overwrite existing X evidence/checkpoint')
    torch.set_num_threads(4)
    torch.manual_seed(a.seed+ord('X'))
    np.random.seed(a.seed+23)
    random.seed(a.seed+17)
    actor=XCompletionBundleActor().to('cuda:0')
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
    H,report,rates,power,noise=build_shared_radio(a.seed,a.active_cells,'cuda:0')
    with torch.no_grad():
        row,trajectory=evaluate_portfolio(
            arch='X',actor=actor.eval(),seed=a.seed,active_cells=a.active_cells,
            packet_bytes=a.packet_bytes,H=H,report=report,rates=rates,
            power=power,noise=noise,greedy=False,
            record_evidence=True,return_trajectory=True)
    zero_prices=torch.zeros(21,43,dtype=torch.float64)
    targets=completed_cohort_targets(trajectory,zero_prices)
    assert_original_packet_reward_reconciles(targets,int(row['timely_bytes']))
    batch=make_x_physical_ppo_batch(trajectory,zero_prices)
    actor.train()
    update=x_physical_ppo_actor_step(
        actor=actor,reference=reference,optimizer=optimizer,batch=batch)
    import dataclasses
    diag=dataclasses.asdict(update)
    print('X_V12_REAL_PHYSICAL_PREFIX_PPO',json.dumps(diag),flush=True)
    result=dict(schema='X-v12-one-physical-cohort-native-PPO',config=vars(a),
                physical=dict(policy=row['policy'],timely_bytes=row['timely_bytes'],
                    offered_bytes=row['offered_bytes'],
                    physical_feedback_shape=list(trajectory.physical_feedback.shape),
                    complete_cohort=row['physical_evidence']['complete_cohort_return_target_validated']),
                update=diag,
                qualification='one real-return actor update; ZERO prefix value baseline; no full X critic or performance claim')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result,indent=2,default=str,sort_keys=True)+'\n')
    os.replace(tmp,a.out)
    ckpt=a.out.with_suffix('.pt')
    checkpoint=dict(schema=result['schema'],actor={k:v.detach().cpu() for k,v in actor.state_dict().items()},
                    reference={k:v.detach().cpu() for k,v in reference.state_dict().items()},
                    optimizer=optimizer.state_dict(),config=dict(seed=a.seed,
                    active_cells=a.active_cells,packet_bytes=a.packet_bytes),update=diag)
    tmp_ck=ckpt.with_suffix('.pt.tmp')
    torch.save(checkpoint,tmp_ck);os.replace(tmp_ck,ckpt)
    print('X_V12_ACCEPTANCE_COMPLETE',json.dumps(dict(out=str(a.out),checkpoint=str(ckpt))),flush=True)

if __name__=='__main__':main()
