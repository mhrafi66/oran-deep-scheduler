"""Resumable, one-fresh-physical-rollout-per-update Architecture R training.

The rollout producer is injected to keep checkpoint/optimizer semantics independently
unit-testable without a Sionna GPU. The production producer uses Sionna and publishes
only causal CSI. No trajectories are reused between PPO updates.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_physical_minibatch import RPhysicalPPOMinibatch
from oran_scheduler.rl.phase6_r_physical_update import update_once_from_physical_minibatch


FORMAT = 'architecture-r-sionna-fresh-physical-ppo-v1'


def _cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def make_optimizers(actor, critic, *, actor_lr=1e-5, critic_lr=2e-5):
    return (torch.optim.Adam(actor.parameters(), lr=actor_lr),
            torch.optim.Adam(critic.parameters(), lr=critic_lr))


def save_checkpoint(run_dir: Path, *, completed: int, seed: int,
                    actor: RRelationalActor, critic: RNetworkV64,
                    actor_optimizer: torch.optim.Adam, critic_optimizer: torch.optim.Adam,
                    actor_lr: float, critic_lr: float, history: list[dict]) -> Path:
    if not 0 <= completed == len(history):
        raise ValueError('Checkpoint count/history mismatch')
    if any(not math.isfinite(float(h['post_update_kl_per_cell'])) for h in history):
        raise ValueError('Nonfinite checkpoint history')
    run_dir.mkdir(parents=True, exist_ok=True)
    dest = run_dir / 'latest.pt'
    tmp = run_dir / 'latest.pt.partial'
    if tmp.exists():
        tmp.unlink()
    state = {
        'format': FORMAT, 'completed': completed, 'seed': seed,
        'actor': _cpu_state(actor), 'critic': _cpu_state(critic),
        'actor_optimizer': actor_optimizer.state_dict(),
        'critic_optimizer': critic_optimizer.state_dict(),
        'actor_lr': actor_lr, 'critic_lr': critic_lr,
        'history': history,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': [x.cpu() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }
    try:
        torch.save(state, tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    (run_dir / 'metrics.jsonl').write_text(
        ''.join(json.dumps(row, sort_keys=True) + '\n' for row in history)
    )
    return dest


def restore_checkpoint(path: Path, *, seed: int,
                       actor: RRelationalActor, critic: RNetworkV64,
                       actor_optimizer: torch.optim.Adam, critic_optimizer: torch.optim.Adam,
                       actor_lr: float, critic_lr: float) -> tuple[int, list[dict]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = torch.load(path, map_location=next(actor.parameters()).device, weights_only=True)
    if data.get('format') != FORMAT or data.get('seed') != seed:
        raise ValueError('Checkpoint format or seed mismatch')
    if (data['actor_lr'], data['critic_lr']) != (actor_lr, critic_lr):
        raise ValueError('Checkpoint LR mismatch')
    if data['completed'] != len(data['history']):
        raise ValueError('Checkpoint history mismatch')
    actor.load_state_dict(data['actor'], strict=True)
    critic.load_state_dict(data['critic'], strict=True)
    actor_optimizer.load_state_dict(data['actor_optimizer'])
    critic_optimizer.load_state_dict(data['critic_optimizer'])
    torch.set_rng_state(data['torch_rng'].cpu())
    if torch.cuda.is_available() and data.get('cuda_rng'):
        torch.cuda.set_rng_state_all([x.cpu() for x in data['cuda_rng']])
    return int(data['completed']), list(data['history'])


def load_initial_weights(path: Path, actor: RRelationalActor, critic: RNetworkV64) -> None:
    """Use 5E1 model weights, not missing 5E1 Adam moments."""
    data = torch.load(path, map_location=next(actor.parameters()).device, weights_only=True)
    if data.get('stage') != 'architecture-R-first-real-physical-ppo-update':
        raise ValueError('Not the trusted Slice 5E1 first-update checkpoint')
    actor.load_state_dict(data['actor'], strict=True)
    critic.load_state_dict(data['critic'], strict=True)


def run_campaign(*, actor: RRelationalActor, critic: RNetworkV64,
                 episode_producer: Callable[[RRelationalActor, RNetworkV64, int, int],
                                            tuple[RPhysicalPPOMinibatch, dict]],
                 run_dir: Path, episodes: int, seed: int,
                 actor_lr: float = 1e-5, critic_lr: float = 2e-5,
                 resume: bool = False, init_checkpoint: Path | None = None,
                 critic_pairs: tuple[tuple[int, int], ...] | None = None,
                 ) -> list[dict]:
    """For each episode: fresh on-policy PHY rollout, GAE, then one Adam step.

    An episode is not counted or checkpointed until BOTH optimizer steps and
    the KL/finite checks succeed. One optimizer state persists throughout.
    """
    if type(episodes) is not int or episodes < 1 or type(seed) is not int or seed < 0:
        raise ValueError('Invalid episode count or seed')
    if not all(math.isfinite(x) and x > 0 for x in (actor_lr, critic_lr)):
        raise ValueError('Invalid learning rates')
    path = run_dir / 'latest.pt'
    if resume:
        if init_checkpoint is not None:
            raise ValueError('Cannot load initial model when resuming a campaign')
        if not path.is_file():
            raise FileNotFoundError(f'No training checkpoint to resume: {path}')
    elif path.exists():
        raise FileExistsError(f'Run already has checkpoint; use --resume: {path}')
    if not resume and init_checkpoint is not None:
        load_initial_weights(init_checkpoint, actor, critic)
    actor_optimizer, critic_optimizer = make_optimizers(
        actor, critic, actor_lr=actor_lr, critic_lr=critic_lr)
    if resume:
        start, history = restore_checkpoint(
            path, seed=seed, actor=actor, critic=critic,
            actor_optimizer=actor_optimizer, critic_optimizer=critic_optimizer,
            actor_lr=actor_lr, critic_lr=critic_lr,
        )
    else:
        start, history = 0, []
        save_checkpoint(
            run_dir, completed=0, seed=seed, actor=actor, critic=critic,
            actor_optimizer=actor_optimizer, critic_optimizer=critic_optimizer,
            actor_lr=actor_lr, critic_lr=critic_lr, history=history,
        )
    if episodes < start:
        raise ValueError('Requested total episode count precedes checkpoint')
    for episode in range(start, episodes):
        # Each episode samples a NEW physical channel/topology/packet RNG.
        # No optimizer update occurs during rollout acquisition.
        actor.eval()
        critic.eval()
        minibatch, physical = episode_producer(actor, critic, episode, seed)
        if not isinstance(minibatch, RPhysicalPPOMinibatch):
            raise TypeError('Episode producer must return a frozen physical PPO minibatch')
        if any(p.grad is not None for p in actor.parameters()):
            actor.zero_grad(set_to_none=True)
        outcome = update_once_from_physical_minibatch(
            actor=actor, critic=critic, minibatch=minibatch,
            actor_lr=actor_lr, critic_lr=critic_lr,
            actor_optimizer=actor_optimizer, critic_optimizer=critic_optimizer,
            critic_pairs=critic_pairs,
        )
        report = {
            'episode': episode + 1,
            'seed': seed + episode,
            'physical': physical,
            'actor_changed_tensors': outcome.actor_changed_tensors,
            'critic_changed_tensors': outcome.critic_changed_tensors,
            'critic_stage_forwards': outcome.critic_stage_forwards,
            'actor_gradient_norm': outcome.actor_gradient_norm,
            'critic_gradient_norm': outcome.critic_gradient_norm,
            'actor_loss_before': outcome.actor_loss_before,
            'critic_loss_before': outcome.critic_loss_before,
            'post_update_kl_per_cell': outcome.post_update_kl_per_cell,
            'clipped_fraction_after': outcome.clipped_fraction_after,
            'update_seconds': outcome.seconds,
        }
        history.append(report)
        save_checkpoint(
            run_dir, completed=episode + 1, seed=seed, actor=actor, critic=critic,
            actor_optimizer=actor_optimizer, critic_optimizer=critic_optimizer,
            actor_lr=actor_lr, critic_lr=critic_lr, history=history,
        )
        print('R_SLICE5E2_FRESH_PHYSICAL_EPISODE_AND_PPO_UPDATE_PASS',
              json.dumps(report, sort_keys=True), flush=True)
        del minibatch
    print('R_SLICE5E2_CAMPAIGN_CHECKPOINT_PASS',
          json.dumps({'completed': len(history), 'path': str(path),
                      'optimizer_state_persistent': True}), flush=True)
    return history
