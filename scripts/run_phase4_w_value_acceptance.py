#!/usr/bin/env python3
"""W v0.8: physical W actor+21-cell 44-component value acceptance.

ONE complete reduced Sionna cohort, actor step using *frozen pre-rollout*
causal values, then ONE critic step from actual full-pool component GAE.
No full V-MPO temperature/KL dual training or checkpoint resume-equivalence.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
from pathlib import Path
import subprocess

import torch

from run_phase6_r_competitive_eval import build_shared_radio
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_physical_vmpo import (
    make_w_physical_actor_batch, w_physical_vmpo_actor_update,
)
from oran_scheduler.rl.portfolio.physical_returns import (
    completed_cohort_targets, physical_boundary_gae,
)
from oran_scheduler.rl.portfolio.w_value_critic import (
    WFullPoolNetworkValue, stack_w_causal_value_frames,
    train_w_causal_value_once,
)


def _git_head():
    result = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,
                            text=True,check=False)
    return result.stdout.strip() if result.returncode == 0 else 'UNVERSIONED'


def _cpu_state(module):
    return {key:value.detach().cpu().clone() for key,value in module.state_dict().items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20490017)
    p.add_argument('--active-cells',type=int,choices=[2,3],default=3)
    p.add_argument('--packet-bytes',type=int,choices=[64,128,256],default=64)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('W v0.8 physical acceptance needs an allocated cuda:0 GPU')
    if args.out.exists() or args.out.with_suffix('.pt').exists():
        raise FileExistsError('Refusing to overwrite prior W physical evidence')
    torch.set_num_threads(min(4,int(os.environ.get('OMP_NUM_THREADS','4'))))
    device='cuda:0'
    torch.manual_seed(args.seed+ord('W'))
    actor=WWholeGroupActor().to(device)
    frozen_reference=copy.deepcopy(actor).eval().requires_grad_(False)
    critic=WFullPoolNetworkValue().to(device)
    actor_optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
    critic_optimizer=torch.optim.Adam(critic.parameters(),lr=2e-4)

    H,report,rates,power,noise=build_shared_radio(args.seed,args.active_cells,device)
    # Important: snapshot each 21-cell causal value input at the BEGINNING of
    # the physical TTI, including warmup and post-arrival packet/ACK drain.
    row,trajectory,value_frames=evaluate_portfolio(
        arch='W',actor=actor.eval(),seed=args.seed,active_cells=args.active_cells,
        packet_bytes=args.packet_bytes,H=H,report=report,rates=rates,
        power=power,noise=noise,greedy=False,record_evidence=True,
        return_trajectory=True,capture_w_value_frames=True,
    )
    if row['timely_bytes'] <= 0:
        raise RuntimeError('No timely physical packet completion in bounded W control')
    frames=stack_w_causal_value_frames(value_frames)
    if frames.physical_ttis != len(trajectory.records):
        raise ValueError('Critic observation/physical feedback clock mismatch')
    duals=torch.zeros(21,43,dtype=torch.float64)  # labeled diagnostic only
    targets=completed_cohort_targets(trajectory,duals)
    critic.eval()
    with torch.no_grad():
        # FROZEN initial critic prediction for this rollout; no later fitting
        # may rewrite its behavior advantage labels.
        frozen_values=critic(frames.to(device)).detach().cpu().double()
    values=torch.cat((frozen_values,torch.zeros(1,21,44,dtype=torch.float64)),dim=0)
    gae=physical_boundary_gae(targets,values,trace_lambda=.95)
    actor_batch=make_w_physical_actor_batch(
        trajectory,duals,frozen_predecision_values=values,trace_lambda=.95,
    )
    actor.train()
    actor_result=w_physical_vmpo_actor_update(
        actor=actor,frozen_reference=frozen_reference,
        optimizer=actor_optimizer,batch=actor_batch,eta=1.,alpha=.1,
    )
    value_result=train_w_causal_value_once(
        critic=critic,optimizer=critic_optimizer,frames=frames,
        component_value_targets=gae.component_value_targets,
    )
    if not actor_result.postupdate_kl_within_initial_budget:
        raise RuntimeError('W actor update exceeded bounded v0.8 KL budget')
    if not (value_result.changed_parameter_tensors > 0
            and value_result.gradient_norm > 0):
        raise RuntimeError('No usable W physical critic update')

    evidence={
        'schema':'W-v0.8-real-physical-actor-plus-21-cell-value-step',
        'qualification':('ONE real-return W actor step and ONE GAE-supervised 44-component '
                         'critic step; cold-start critic; ZERO cost duals; no eta/alpha '
                         'optimizer, independent campaign, resume guarantee, or performance claim'),
        'source':'Phase-IV W V-MPO, 21-cell corrected physical/HARQ world',
        'seed':args.seed,'git_head':_git_head(),
        'smoke':row,
        'actor_update':dataclasses.asdict(actor_result),
        'critic_update':dataclasses.asdict(value_result),
        'critic_value_shape':list(frozen_values.shape),
        'physical_feedback_shape':list(trajectory.physical_feedback.shape),
        'frozen_actor_reference':True,
        'critic_inputs':'21-cell causal full-pool prior-to-PHY snapshots',
    }
    checkpoint={
        'schema':evidence['schema'],'seed':args.seed,'git_head':evidence['git_head'],
        'actor':_cpu_state(actor),'actor_reference':_cpu_state(frozen_reference),
        'critic':_cpu_state(critic),'actor_optimizer':actor_optimizer.state_dict(),
        'critic_optimizer':critic_optimizer.state_dict(),'duals':duals,
        'torch_cpu_rng_state':torch.get_rng_state(),
        'torch_cuda_rng_state':torch.cuda.get_rng_state(device),
        'evidence':evidence,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    ckpt=args.out.with_suffix('.pt')
    torch.save(checkpoint,ckpt)
    args.out.write_text(json.dumps(evidence,indent=2,sort_keys=True)+'\n')
    print('W_21_CELL_CAUSAL_VALUE_UPDATE',json.dumps(dataclasses.asdict(value_result)),flush=True)
    print('W_V08_ACTOR_REAL_RETURN_UPDATE',json.dumps(dataclasses.asdict(actor_result)),flush=True)
    print('W_V08_COMPLETE',json.dumps({'out':str(args.out),'checkpoint':str(ckpt)}),flush=True)


if __name__ == '__main__':
    main()
