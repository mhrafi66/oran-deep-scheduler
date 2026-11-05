"""Synthetic Phase VI R actor + network critic prefix PPO numerical benchmark.

No Sionna PHY is invoked. All packets, radio features, and feedback are fixture
values, NOT a simulated policy-performance result. Tests numerical training
updates, old-policy replay, physical-time C7, and resource ceilings only.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_prefix_ppo import (
    NUM_CELLS, STAGES, STATES, COMPONENTS, RFrozenMultipliers,
    sample_local_world, replay_local_world, build_joint_prefix,
    physical_time_gae, network_stage_advantages,
    prefix_ppo_loss, component_value_loss,
)
from tests.rl.test_phase6_r_network_critic import fixture


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu')
    p.add_argument('--warmup', type=int, default=0)
    p.add_argument('--iterations', type=int, default=1)
    p.add_argument('--memory-ceiling-gib', type=float, default=36.)
    args = p.parse_args()
    if args.warmup < 0 or args.iterations < 1 or args.memory_ceiling_gib <= 0:
        p.error('Require warmup >=0, iterations >=1, memory ceiling >0')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('An allocated CUDA GPU is required')
    torch.set_num_threads(4)
    torch.manual_seed(6014)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(6014)
    base = fixture(stage=0, device=device)
    fulls = tuple(c.full for c in base.cells)
    observations = tuple(from_phase4(full, (0, 2, 33)) for full in fulls)
    actor = RRelationalActor().to(device).train()
    critic = RNetworkV64().to(device).train()
    opt_actor = torch.optim.Adam(actor.parameters(), lr=1e-4, eps=1e-8)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=2e-4, eps=1e-8)
    dual = RFrozenMultipliers.snapshot(torch.full((NUM_CELLS,43),.1,device=device))

    def iteration() -> tuple[float, float, float, float]:
        with torch.no_grad():
            sample = sample_local_world(actor, observations)
            joint = [build_joint_prefix(full_cells=fulls, observations=observations,
                     sample=sample,stage=s,links=base.links) for s in range(STATES)]
            old_values = torch.stack([critic(j) for j in joint],dim=0)[None,:,:,:]
            physical = torch.zeros(1,NUM_CELLS,COMPONENTS,device=device)
            # Explicit synthetic ledger increments; do NOT present as Sionna.
            physical[0,:,0] = .0008
            physical[0,:,1] = .0002
            physical[0,:,41] = -.0001
            targets = physical_time_gae(
                frozen_prefix_values=old_values, physical_feedback=physical,
                bootstrap=None,terminal=True)
            advantages = network_stage_advantages(targets,dual)
        opt_actor.zero_grad(set_to_none=True)
        opt_critic.zero_grad(set_to_none=True)
        replay = replay_local_world(actor, observations, sample)
        ppo = prefix_ppo_loss(
            current_logp=replay.stage_logp[None,:,:],
            old_logp=sample.old_stage_logp[None,:,:],
            entropy=replay.entropy[None,:,:],
            genuine=sample.genuine[None,:,:],
            scalar_advantage=advantages,
            clip_epsilon=.1, entropy_coefficient=.001, kl_limit_per_cell=.02)
        actor_loss = ppo.policy_loss - ppo.entropy_bonus
        actor_loss.backward()
        actor_grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        opt_actor.step()

        preds = torch.stack([critic(j) for j in joint],dim=0)[None,:,:,:]
        masks = torch.stack([critic.value_mask(j) for j in joint],dim=0)[None,:,:,:]
        critic_loss = component_value_loss(current_values=preds,
            frozen_targets=targets.returns,valid=masks)
        critic_loss.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(critic.parameters(),1.)
        opt_critic.step()
        result = (float(actor_loss.detach()),float(critic_loss.detach()),
                  float(actor_grad.detach()),float(critic_grad.detach()))
        if not all(math.isfinite(x) for x in result):
            raise AssertionError('Nonfinite PPO loss or gradient')
        if not sample.genuine.any():
            raise AssertionError('Fixture did not generate a learnable stage')
        if ppo.early_stop:
            raise AssertionError('Old=current policy should have ~zero KL in this smoke')
        return result

    for _ in range(args.warmup):
        iteration()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times=[]
    steps=[]
    for _ in range(args.iterations):
        start=time.perf_counter()
        steps.append(iteration())
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        times.append(time.perf_counter()-start)
    allocated=reserved=None
    if device.type=='cuda':
        allocated=torch.cuda.max_memory_allocated(device)
        reserved=torch.cuda.max_memory_reserved(device)
        if reserved > args.memory_ceiling_gib * 2**30:
            raise RuntimeError('Numerical PPO slice exceeded allocated GPU memory ceiling')
    results = {
        'device':str(device), 'cells':NUM_CELLS, 'stages':STAGES,
        'rbg_per_cell':18, 'full_pool_ues_per_cell':40,
        'actor_parameters':sum(p.numel() for p in actor.parameters()),
        'network_critic_parameters':sum(p.numel() for p in critic.parameters()),
        'warmup':args.warmup,'iterations':args.iterations,
        'mean_update_seconds':statistics.mean(times),
        'max_update_seconds':max(times),
        'last_actor_loss':steps[-1][0],
        'last_critic_loss':steps[-1][1],
        'last_actor_preclip_grad_norm':steps[-1][2],
        'last_critic_preclip_grad_norm':steps[-1][3],
        'peak_allocated_bytes':allocated,'peak_reserved_bytes':reserved,
        'radio_input':'SYNTHETIC_PUBLISHED_FIXTURE',
        'feedback':'SYNTHETIC_NUMERICAL_ONLY',
        'physical_ttis_simulated':0,
    }
    print('R_PREFIX_PPO_SLICE4_METRICS',json.dumps(results,sort_keys=True),flush=True)
    print('PHASE6_R_PREFIX_PPO_PHYSICAL_GAE_PASS',flush=True)
    print('PHASE6_R_PREFIX_PPO_21LOCAL_POLICY_REPLAY_PASS',flush=True)
    print('PHASE6_R_PREFIX_PPO_ACTOR_CRITIC_BACKPROP_PASS',flush=True)
    print('PHASE6_R_PREFIX_PPO_SYNTHETIC_ONLY_PASS',flush=True)


if __name__ == '__main__':
    main()
