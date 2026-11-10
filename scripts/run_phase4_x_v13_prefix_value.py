#!/usr/bin/env python3
"""v1.3 bounded GPU acceptance: one real-return X PPO + learned PREFIX critic.

No synthetic completion credit, no post-barrier observations in critic input.
The first cold-start baseline is zero BY INITIALIZATION; the critic learned
from that cohort can be used on a future fresh cohort (not yet in this runner).
No sustained training / no original-demand dual update / no performance claim.
"""
from __future__ import annotations
import argparse,copy,dataclasses,json,os,random
from pathlib import Path
import numpy as np
import torch
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from run_phase6_r_competitive_eval import build_shared_radio
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.x_physical_ppo import (make_x_physical_ppo_batch,
    x_physical_ppo_actor_step)
from oran_scheduler.rl.portfolio.x_prefix_value import (XFullPoolPrefixValue,
    make_x_causal_prefix_batch,train_x_prefix_value_once)
from oran_scheduler.rl.portfolio.physical_returns import (completed_cohort_targets,
    physical_boundary_gae,assert_original_packet_reward_reconciles)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20490017)
    p.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    p.add_argument('--packet-bytes',type=int,choices=(64,128,256),default=64)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('X v1.3 requires allocated cuda:0 GPU')
    if a.out.exists() or a.out.with_suffix('.pt').exists():
        raise FileExistsError('X v1.3 refuses to overwrite existing evidence')
    torch.set_num_threads(4)
    torch.manual_seed(a.seed+ord('X'))
    np.random.seed(a.seed+23)
    random.seed(a.seed+17)
    device='cuda:0'
    actor=XCompletionBundleActor().to(device)
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    critic=XFullPoolPrefixValue().to(device)
    actor_optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
    critic_optimizer=torch.optim.Adam(critic.parameters(),lr=2e-4)
    H,report,rates,power,noise=build_shared_radio(a.seed,a.active_cells,device)
    with torch.no_grad():
        row,traj,frames=evaluate_portfolio(
            arch='X',actor=actor.eval(),seed=a.seed,active_cells=a.active_cells,
            packet_bytes=a.packet_bytes,H=H,report=report,rates=rates,
            power=power,noise=noise,greedy=False,
            record_evidence=True,return_trajectory=True,capture_x_value_frames=True)
    batch=make_x_causal_prefix_batch(trajectory=traj,frames=frames)
    duals=torch.zeros(21,43,dtype=torch.float64)  # bounded diagnostic only
    targets=completed_cohort_targets(traj,duals)
    assert_original_packet_reward_reconciles(targets,int(row['timely_bytes']))
    critic.eval()
    with torch.no_grad():
        frozen_prefix_values=critic(batch.to(device)).detach().cpu().double()
    if frozen_prefix_values.shape!=(len(traj.records),21,16,44):
        raise ValueError('X value critic produced wrong native dimensions')
    predecision_values=torch.cat((frozen_prefix_values[:,:,0],
        torch.zeros(1,21,44,dtype=torch.float64)),0)
    gae=physical_boundary_gae(targets,predecision_values,trace_lambda=.95)
    actor_batch=make_x_physical_ppo_batch(
        traj,duals,frozen_prefix_values=frozen_prefix_values)
    actor.train()
    actor_step=x_physical_ppo_actor_step(actor=actor,reference=reference,
        optimizer=actor_optimizer,batch=actor_batch)
    if not actor_step.accepted:
        raise RuntimeError('X real PPO rejected due to post-step likelihood guard')
    critic_step=train_x_prefix_value_once(critic=critic,optimizer=critic_optimizer,
        batch=batch,component_value_targets=gae.component_value_targets)
    if not (critic_step.gradient_norm>0 and critic_step.changed_parameter_tensors>0):
        raise RuntimeError('X prefix critic did not update')
    diag_actor=dataclasses.asdict(actor_step)
    diag_critic=dataclasses.asdict(critic_step)
    diag_critic['frozen_prefix_value_absmax']=float(frozen_prefix_values.abs().max())
    print('X_V13_CAUSAL_PREFIX_VALUE_UPDATE',json.dumps(diag_critic),flush=True)
    print('X_V13_REAL_PREFIX_PPO_UPDATE',json.dumps(diag_actor),flush=True)
    output={'schema':'X-v13-real-physical-prefix-critic-and-PPO-one-step',
        'config':{'seed':a.seed,'active_cells':a.active_cells,'packet_bytes':a.packet_bytes},
        'physical':{'timely_bytes':row['timely_bytes'],'offered_bytes':row['offered_bytes'],
          'feedback_shape':list(traj.physical_feedback.shape),
          'genuine_components':int(batch.genuine.sum()),
          'closed_cohort':row['physical_evidence']['complete_cohort_return_target_validated']},
        'critic':diag_critic,'actor':diag_actor,
        'qualification':'ONE real-return PPO actor and ONE learned 16-stage causal critic update; '
        'cold-start baseline zero, service prices zero, no repeated cohort or performance claim'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,a.out)
    checkpoint={'schema':output['schema'],
        'actor':{k:v.detach().cpu() for k,v in actor.state_dict().items()},
        'critic':{k:v.detach().cpu() for k,v in critic.state_dict().items()},
        'actor_optimizer':actor_optimizer.state_dict(),
        'critic_optimizer':critic_optimizer.state_dict(),
        'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state(device),
        'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
        'evidence':output}
    chk=a.out.with_suffix('.pt')
    tmp_chk=chk.with_suffix('.pt.tmp')
    torch.save(checkpoint,tmp_chk)
    os.replace(tmp_chk,chk)
    print('X_V13_ACCEPTANCE_COMPLETE',json.dumps({'out':str(a.out),'checkpoint':str(chk)}),flush=True)

if __name__=='__main__':
    main()
