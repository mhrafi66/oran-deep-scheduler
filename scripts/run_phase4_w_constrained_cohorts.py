#!/usr/bin/env python3
"""v1.0: bounded W V-MPO + 21x43 real service prices, frozen per cohort.

Training consists of fresh on-policy completed cohorts. After every FOUR
training cohorts, evaluate the SAME current frozen actor on four NEW,
independent completed Sionna cohorts, then update the full 21x43 dual prices.
Only the NEXT training cohort sees the changed public service-price features.
This diagnostic still uses a reduced 3-active-cell, 18-PRB, 11-TTI setting:
NOT the final 21-active-cell constrained training protocol or benchmark.

Example:
    python -u scripts/run_phase4_w_constrained_cohorts.py \
       --run-dir ~/ORAN_V10_W --episodes 1
    python -u scripts/run_phase4_w_constrained_cohorts.py \
       --run-dir ~/ORAN_V10_W --episodes 4 --resume
    python -u scripts/run_phase4_w_constrained_cohorts.py \
       --run-dir ~/ORAN_V10_W --episodes 5 --resume
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess

import numpy as np
import torch

from run_phase6_r_competitive_eval import build_shared_radio
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.rl.portfolio.w_adaptive_vmpo import (
    WAdaptiveVMPOPrices, w_adaptive_vmpo_step,
)
from oran_scheduler.rl.portfolio.w_physical_vmpo import make_w_physical_actor_batch
from oran_scheduler.rl.portfolio.physical_returns import (
    completed_cohort_targets, physical_boundary_gae,
)
from oran_scheduler.rl.portfolio.w_value_critic import (
    WFullPoolNetworkValue, stack_w_causal_value_frames, train_w_causal_value_once,
)


SOURCE_PATHS = (
    'scripts/run_phase4_w_constrained_cohorts.py',
    'src/oran_scheduler/simulator/phase4_objective.py',
    'src/oran_scheduler/rl/portfolio/w_service_duals.py',
    'scripts/run_phase4_portfolio_world_smoke.py',
    'src/oran_scheduler/rl/portfolio/w_adaptive_vmpo.py',
    'src/oran_scheduler/rl/portfolio/w_physical_vmpo.py',
    'src/oran_scheduler/rl/portfolio/w_value_critic.py',
    'src/oran_scheduler/rl/portfolio/physical_returns.py',
)


def source_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for relative in SOURCE_PATHS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f'Cannot verify v0.9 source: {path}')
        h.update(relative.encode('utf-8'))
        h.update(path.read_bytes())
    return h.hexdigest()


def git_revision() -> str:
    proc = subprocess.run(['git','rev-parse','HEAD'],text=True,
                          capture_output=True,check=False)
    return proc.stdout.strip() if proc.returncode == 0 else 'UNVERSIONED'


def _states(models: dict) -> dict:
    return {name:module.state_dict() for name,module in models.items()}


def _numpy_state_save() -> dict:
    x = np.random.get_state()
    return dict(bit_generator=x[0], keys=torch.from_numpy(x[1].astype('int64')),
                position=int(x[2]), has_gauss=int(x[3]), cached=float(x[4]))


def _numpy_state_restore(x: dict) -> None:
    np.random.set_state((x['bit_generator'],x['keys'].cpu().numpy().astype('uint32'),
                         x['position'],x['has_gauss'],x['cached']))


def _atomic_torch_save(data: dict, destination: Path) -> None:
    tmp = destination.with_suffix('.incomplete')
    torch.save(data, tmp)
    os.replace(tmp, destination)


def _atomic_json_save(data: dict, destination: Path) -> None:
    tmp = destination.with_suffix('.incomplete')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    os.replace(tmp, destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir',type=Path,required=True)
    cli.add_argument('--episodes',type=int,default=2,
                     help='Absolute number of completed training cohorts; dual evaluation at cohort 4')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--seed',type=int,default=20490017)
    cli.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    cli.add_argument('--packet-bytes',type=int,choices=(64,128,256),default=64)
    args = cli.parse_args()
    if args.episodes < 1 or args.episodes > 6:
        cli.error('v1.0 is a bounded 1-6 cohort constrained diagnostic, not a production trainer')
    if not torch.cuda.is_available():
        raise RuntimeError('v0.9 real Sionna acceptance requires active cuda:0 allocation')
    torch.set_num_threads(min(4,int(os.getenv('OMP_NUM_THREADS','4'))))
    root = args.run_dir.expanduser().resolve()
    checkpoint_path = root/'w_v10_checkpoint.pt'
    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f'Cannot resume without {checkpoint_path}')
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite a previous W campaign: {root}')
    root.mkdir(parents=True,exist_ok=True)

    config = dict(seed=args.seed,active_cells=args.active_cells,
                  packet_bytes=args.packet_bytes,service_dual_initial=.1,
                  service_dual_lr=.01,dual_eval_cohorts=4)
    fingerprint = source_hash()
    device = 'cuda:0'

    # Same parameter initialization and optimizer construction order on fresh
    # and resumed runs. On resume, reload all states AND random generators.
    torch.manual_seed(args.seed+ord('W'))
    random.seed(args.seed+17)
    np.random.seed(args.seed+23)
    actor = WWholeGroupActor().to(device)
    critic = WFullPoolNetworkValue().to(device)
    prices = WAdaptiveVMPOPrices().to(device)
    modules = dict(actor=actor,critic=critic,prices=prices)
    actor_optimizer = torch.optim.Adam(actor.parameters(),lr=1e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(),lr=2e-4)
    eta_optimizer = torch.optim.Adam([prices.raw_eta],lr=2e-3)
    alpha_optimizer = torch.optim.Adam([prices.raw_alpha],lr=2e-3)
    optimizers = dict(actor=actor_optimizer,critic=critic_optimizer,
                      eta=eta_optimizer,alpha=alpha_optimizer)
    dual_controller = WServiceDualController(initial=.1,lr=.01)
    dual_evaluations = []
    start = 0
    reports = []
    if args.resume:
        # Only load a checkpoint CREATED LOCALLY BY THIS SCRIPT, never an
        # untrusted .pt. weights_only=True avoids unrestricted pickle.
        checkpoint = torch.load(checkpoint_path,map_location=device,weights_only=True)
        if (checkpoint.get('schema') != 'W-v10-constrained-bounded-cohorts'
                or checkpoint.get('config') != config
                or checkpoint.get('source_sha256') != fingerprint):
            raise ValueError('Incompatible W checkpoint/config/source; no resume')
        for name,module in modules.items():
            module.load_state_dict(checkpoint['modules'][name])
        for name,optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint['optimizers'][name])
        torch.set_rng_state(checkpoint['cpu_rng_state'].cpu())
        torch.cuda.set_rng_state(checkpoint['cuda_rng_state'].cpu(),device=device)
        random.setstate(checkpoint['python_rng_state'])
        _numpy_state_restore(checkpoint['numpy_rng_state'])
        start=int(checkpoint['next_episode'])
        reports=checkpoint['reports']
        dual_controller.load_state_dict(checkpoint['service_dual_controller'])
        dual_evaluations=checkpoint['dual_evaluations']
        if args.episodes < start:
            raise ValueError('Requested total episodes cannot be less than completed episodes')
        print('W_V10_RESUMED',json.dumps({'next_episode':start,'source_sha256':fingerprint}),flush=True)

    for index in range(start,args.episodes):
        episode_seed=args.seed + index*1009
        reference=copy.deepcopy(actor).eval().requires_grad_(False)
        H,report,rates,power,noise=build_shared_radio(episode_seed,args.active_cells,device)
        row,trajectory,frame_sequence=evaluate_portfolio(
            arch='W',actor=actor.eval(),seed=episode_seed,
            active_cells=args.active_cells,packet_bytes=args.packet_bytes,
            H=H,report=report,rates=rates,power=power,noise=noise,
            greedy=False,record_evidence=True,return_trajectory=True,
            capture_w_value_frames=True,
            frozen_service_duals=dual_controller.snapshot(),
            service_dual_version=dual_controller.version,
        )
        frames=stack_w_causal_value_frames(frame_sequence)
        prices_snapshot=dual_controller.snapshot()
        targets=completed_cohort_targets(trajectory,prices_snapshot)
        if targets.dual_version != dual_controller.version:
            raise RuntimeError('Live physical dual version drift during training cohort')
        critic.eval()
        with torch.no_grad():
            frozen=critic(frames.to(device)).detach().cpu().double()
        terminal=torch.zeros(1,21,44,dtype=torch.float64)
        timeline=torch.cat((frozen,terminal),dim=0)
        gae=physical_boundary_gae(targets,timeline,trace_lambda=.95)
        batch=make_w_physical_actor_batch(
            trajectory,prices_snapshot,frozen_predecision_values=timeline,trace_lambda=.95,
        )
        actor.train()
        actor_step=w_adaptive_vmpo_step(
            actor=actor,reference=reference,actor_optimizer=actor_optimizer,
            prices=prices,eta_optimizer=eta_optimizer,
            alpha_optimizer=alpha_optimizer,batch=batch,
        )
        value_step=train_w_causal_value_once(
            critic=critic,optimizer=critic_optimizer,frames=frames,
            component_value_targets=gae.component_value_targets,
        )
        if not (math.isfinite(actor_step.reference_kl_after)
                and value_step.changed_parameter_tensors > 0):
            raise RuntimeError('Nonfinite or ineffective W physical learner update')
        result=dict(episode=index,episode_seed=episode_seed,
                    timely_bytes=row['timely_bytes'],offered_bytes=row['offered_bytes'],
                    actor=dataclasses.asdict(actor_step),
                    critic=dataclasses.asdict(value_step),
                    frozen_value_absmax=float(frozen.abs().max()),
                    real_physical_feedback_ttis=int(trajectory.physical_feedback.shape[0]),
                    frozen_service_duals=dict(version=dual_controller.version,
                          min=float(prices_snapshot.min()),max=float(prices_snapshot.max())),
                    source_sha256=fingerprint)
        reports.append(result)
        # Phase IV 43-component constraint evaluation is NOT taken from stale
        # Q predictions, incomplete rollouts or replay. Every fourth training
        # cohort, freeze the UPDATED actor and gather four independent, fully
        # closed evaluation cohorts under the SAME old prices. No actor update
        # occurs while these four evaluation traces are collected.
        if (index + 1) % 4 == 0:
            frozen_actor=copy.deepcopy(actor).eval().requires_grad_(False)
            eval_targets=[]
            eval_ids=[]
            evaluation_reports=[]
            for j in range(4):
                eval_seed=args.seed + 500000 + (index // 4)*10000 + j*103
                eval_id=f'v10-block-{(index+1)//4}-seed-{eval_seed}'
                if eval_id in dual_controller.used_evaluation_ids:
                    raise RuntimeError('Refusing to reuse a service-dual evaluation seed')
                e_H,e_report,e_rates,e_power,e_noise=build_shared_radio(
                    eval_seed,args.active_cells,device)
                e_row,e_traj=evaluate_portfolio(
                    arch='W',actor=frozen_actor,seed=eval_seed,
                    active_cells=args.active_cells,packet_bytes=args.packet_bytes,
                    H=e_H,report=e_report,rates=e_rates,power=e_power,noise=e_noise,
                    greedy=False,record_evidence=True,return_trajectory=True,
                    frozen_service_duals=prices_snapshot,
                    service_dual_version=dual_controller.version,
                )
                e_target=completed_cohort_targets(e_traj,prices_snapshot)
                if e_target.dual_version != dual_controller.version:
                    raise RuntimeError('Evaluation did not freeze service prices')
                eval_targets.append(e_target)
                eval_ids.append(eval_id)
                evaluation_reports.append(dict(seed=eval_seed,id=eval_id,
                    timely_bytes=e_row['timely_bytes'],offered_bytes=e_row['offered_bytes'],
                    cost_sum=float(e_target.feedback[:,:,1:].sum())))
            delta=dual_controller.update_from_completed_evaluations(
                eval_targets,eval_ids)
            dual_evaluations.append(dict(at_training_cohort=index,
                 evaluation_cohorts=evaluation_reports,
                 update=dataclasses.asdict(delta)))
            print('W_V10_43_COST_DUAL_UPDATE',
                  json.dumps(dual_evaluations[-1]),flush=True)

        # Checkpoint at the END of each fully closed cohort. Actor/critic,
        # optimizer moments, duals and all major RNG sources persist; the
        # simulator is constructed deterministically for the NEXT cohort.
        checkpoint = dict(
            schema='W-v10-constrained-bounded-cohorts',config=config,
            source_sha256=fingerprint,git_head=git_revision(),
            next_episode=index+1,reports=reports,
            modules=_states(modules),
            optimizers={name:opt.state_dict() for name,opt in optimizers.items()},
            service_dual_controller=dual_controller.state_dict(),
            dual_evaluations=dual_evaluations, cpu_rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state(device),
            python_rng_state=random.getstate(),numpy_rng_state=_numpy_state_save(),
        )
        _atomic_torch_save(checkpoint,checkpoint_path)
        _atomic_json_save(dict(schema=checkpoint['schema'],config=config,
                               source_sha256=fingerprint,git_head=checkpoint['git_head'],
                               next_episode=index+1,reports=reports,
                               service_dual_version=dual_controller.version,
                               service_duals=dual_controller.snapshot().tolist(),
                               dual_evaluations=dual_evaluations,
                               qualification='small fresh 3-active-cell cohorts; four NEW frozen-policy '
                               'evaluations per 43-cost dual step; NO full-scale QoS proof or Astra audit'),
                          root/'results.json')
        print('W_V10_COHORT_COMPLETE',json.dumps(result),flush=True)
    print('W_V10_COMPLETE',json.dumps(dict(completed=len(reports),
               checkpoint=str(checkpoint_path),report=str(root/'results.json'))),flush=True)


if __name__=='__main__':
    main()
