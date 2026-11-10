#!/usr/bin/env python3
"""v0.9: fresh W physical cohorts with learned value, eta/alpha, checkpoint/resume.

SMOKE ONLY: corrected reduced 3-active-cell radio, 11 TTIs per cohort,
ZERO USER/CLASS PRICES (no claim of constrained full-scale training).

Unlike v0.8, actor, critic and both adaptive V-MPO prices persist across
independent fresh cohorts. Per-cohort source/RNG checkpoint is atomic. The
first critic starts cold; all subsequent cohorts use its updated outputs.

Example (inside active CHPC GPU allocation):
    python -u scripts/run_phase4_w_adaptive_cohorts.py \
      --run-dir "$HOME/ORAN_V09_W_DIAGNOSTIC" --episodes 2
    # later, resume the same run with an increased ABSOLUTE total:
    python -u scripts/run_phase4_w_adaptive_cohorts.py \
      --run-dir "$HOME/ORAN_V09_W_DIAGNOSTIC" --episodes 3 --resume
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
    'scripts/run_phase4_w_adaptive_cohorts.py',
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
                     help='Absolute number of COMPLETE fresh cohorts; 2 initially')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--seed',type=int,default=20490017)
    cli.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    cli.add_argument('--packet-bytes',type=int,choices=(64,128,256),default=64)
    args = cli.parse_args()
    if args.episodes < 1 or args.episodes > 4:
        cli.error('v0.9 is a bounded 1-4 cohort diagnostic, not a production trainer')
    if not torch.cuda.is_available():
        raise RuntimeError('v0.9 real Sionna acceptance requires active cuda:0 allocation')
    torch.set_num_threads(min(4,int(os.getenv('OMP_NUM_THREADS','4'))))
    root = args.run_dir.expanduser().resolve()
    checkpoint_path = root/'w_v09_checkpoint.pt'
    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f'Cannot resume without {checkpoint_path}')
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite a previous W campaign: {root}')
    root.mkdir(parents=True,exist_ok=True)

    config = dict(seed=args.seed,active_cells=args.active_cells,
                  packet_bytes=args.packet_bytes,zero_service_duals=True)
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
    duals = torch.zeros(21,43,dtype=torch.float64)  # STRICTLY DIAGNOSTIC
    start = 0
    reports = []
    if args.resume:
        # Only load a checkpoint CREATED LOCALLY BY THIS SCRIPT, never an
        # untrusted .pt. weights_only=True avoids unrestricted pickle.
        checkpoint = torch.load(checkpoint_path,map_location=device,weights_only=True)
        if (checkpoint.get('schema') != 'W-v09-adaptive-bounded-cohorts'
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
        if args.episodes < start:
            raise ValueError('Requested total episodes cannot be less than completed episodes')
        print('W_V09_RESUMED',json.dumps({'next_episode':start,'source_sha256':fingerprint}),flush=True)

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
        )
        frames=stack_w_causal_value_frames(frame_sequence)
        targets=completed_cohort_targets(trajectory,duals)
        critic.eval()
        with torch.no_grad():
            frozen=critic(frames.to(device)).detach().cpu().double()
        terminal=torch.zeros(1,21,44,dtype=torch.float64)
        timeline=torch.cat((frozen,terminal),dim=0)
        gae=physical_boundary_gae(targets,timeline,trace_lambda=.95)
        batch=make_w_physical_actor_batch(
            trajectory,duals,frozen_predecision_values=timeline,trace_lambda=.95,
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
                    frozen_service_duals='all zero; diagnostic only',
                    source_sha256=fingerprint)
        reports.append(result)

        # Checkpoint at the END of each fully closed cohort. Actor/critic,
        # optimizer moments, duals and all major RNG sources persist; the
        # simulator is constructed deterministically for the NEXT cohort.
        checkpoint = dict(
            schema='W-v09-adaptive-bounded-cohorts',config=config,
            source_sha256=fingerprint,git_head=git_revision(),
            next_episode=index+1,reports=reports,
            modules=_states(modules),
            optimizers={name:opt.state_dict() for name,opt in optimizers.items()},
            service_duals=duals, cpu_rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state(device),
            python_rng_state=random.getstate(),numpy_rng_state=_numpy_state_save(),
        )
        _atomic_torch_save(checkpoint,checkpoint_path)
        _atomic_json_save(dict(schema=checkpoint['schema'],config=config,
                               source_sha256=fingerprint,git_head=checkpoint['git_head'],
                               next_episode=index+1,reports=reports,
                               qualification='small fresh 3-active-cell cohorts; '
                               'no 43-cost price updates, full-scale QoS proof or Astra audit'),
                          root/'results.json')
        print('W_V09_COHORT_COMPLETE',json.dumps(result),flush=True)
    print('W_V09_COMPLETE',json.dumps(dict(completed=len(reports),
               checkpoint=str(checkpoint_path),report=str(root/'results.json'))),flush=True)


if __name__=='__main__':
    main()
