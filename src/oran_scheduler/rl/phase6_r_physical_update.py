"""Architecture R: first real-physical-trajectory PPO actor/critic update.

Uses the existing Slice-4 whole-stage PPO objective and a fixed physical-time
GAE minibatch from Slice 5D2B. One actor Adam step and one critic Adam step.
Critic gradient is accumulated across ALL [physical TTI, prefix state] pairs,
without retaining 81 network forward graphs at once. No new PHY is sampled.

This is a learning-pipeline smoke test, not evidence of improved policy quality.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter
import math

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64, NUM_CELLS
from oran_scheduler.rl.phase6_r_physical_minibatch import (
    RPhysicalPPOMinibatch, replay_physical_ppo_dry_run,
)
from oran_scheduler.rl.phase6_r_prefix_ppo import STAGES, STATES, COMPONENTS


@dataclass(frozen=True)
class RPhysicalPPOFirstUpdate:
    physical_ttis: int
    genuine_stages: int
    critic_stage_forwards: int
    actor_loss_before: float
    critic_loss_before: float
    entropy_bonus_before: float
    actor_gradient_norm: float
    critic_gradient_norm: float
    actor_changed_tensors: int
    critic_changed_tensors: int
    post_update_kl_per_cell: float
    clipped_fraction_after: float
    max_actor_stage_logp_change: float
    seconds: float


def _snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: x.detach().clone() for k, x in module.state_dict().items()}


def _changed(module: torch.nn.Module, old: dict[str, torch.Tensor]) -> int:
    return sum(not torch.equal(x, old[k]) for k, x in module.state_dict().items())


def _finite_nonzero_grad_norm(module: torch.nn.Module, limit: float) -> float:
    grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
    if not grads or any(not bool(torch.isfinite(g).all()) for g in grads):
        raise RuntimeError('Missing or nonfinite optimizer gradients')
    norm = torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=limit)
    norm_float = float(norm.detach())
    if not math.isfinite(norm_float) or norm_float <= 0:
        raise RuntimeError('Nonfinite or zero gradient norm')
    return norm_float


def update_once_from_physical_minibatch(
    *, actor: RRelationalActor, critic: RNetworkV64,
    minibatch: RPhysicalPPOMinibatch,
    actor_lr: float = 1e-5, critic_lr: float = 2e-5,
    grad_clip: float = .5, clip_epsilon: float = .1,
    entropy_coefficient: float = .001,
    kl_limit_per_cell: float = .02,
    critic_pairs: tuple[tuple[int, int], ...] | None = None,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
) -> RPhysicalPPOFirstUpdate:
    """Perform one *real* parameter update, rollback on any failed invariant.

    Defaults to every one of the T*9 critic prefix states. `critic_pairs` is
    only for fast unit tests / explicitly reported subsampled smoke tests;
    in this mode the loss is unbiased under uniform sampling by averaging
    selected pairs, while the actor still uses all physical TTIs.
    """
    if not isinstance(actor, RRelationalActor) or not isinstance(critic, RNetworkV64):
        raise TypeError('Expected existing Architecture R actor and network critic')
    if not isinstance(minibatch, RPhysicalPPOMinibatch):
        raise TypeError('Expected validated frozen physical PPO minibatch')
    if not all(math.isfinite(x) and x > 0 for x in (actor_lr, critic_lr, grad_clip)):
        raise ValueError('Learning rates and gradient clipping must be positive and finite')
    if not 0 < clip_epsilon < 1 or entropy_coefficient < 0 or kl_limit_per_cell <= 0:
        raise ValueError('Invalid PPO hyperparameters')
    if not minibatch.genuine.any():
        raise ValueError('No genuine stochastic actor decisions to train on')
    if not minibatch.value_valid.any():
        raise ValueError('No valid centralized critic targets')
    if any(x.requires_grad for x in (
        minibatch.old_logp, minibatch.scalar_advantage,
        minibatch.value_targets, minibatch.frozen_values,
    )):
        raise ValueError('PPO old-policy/GAE evidence must be frozen')
    if len(minibatch.frames) != len(minibatch.timeline):
        raise ValueError('Physical time and critic frames are misaligned')
    t = len(minibatch.timeline)
    if (minibatch.value_targets.shape != (t, STATES, NUM_CELLS, COMPONENTS) or
        minibatch.value_valid.shape != (t, STATES, NUM_CELLS, COMPONENTS)):
        raise ValueError('Invalid full physical-time critic batch')

    if critic_pairs is None:
        pairs = tuple((i, s) for i in range(t) for s in range(STATES))
    else:
        pairs = tuple(critic_pairs)
        if (not pairs or len(set(pairs)) != len(pairs) or
            any(type(i) is not int or type(s) is not int or
                not 0 <= i < t or not 0 <= s < STATES for i, s in pairs)):
            raise ValueError('Invalid critic minibatch prefix pairs')

    actor_device = next(actor.parameters()).device
    critic_device = next(critic.parameters()).device
    if actor_device != critic_device:
        raise ValueError('Actor and critic must use one allocated device')
    if next(actor.parameters()).dtype != torch.float32 or next(critic.parameters()).dtype != torch.float32:
        raise ValueError('Full-precision float32 update required')

    # Backwards-compatible: Slice 5E1 callers create temporary Adam optimizers.
    # Iterative training supplies persistent optimizers across fresh rollouts.
    def validate_optimizer(opt, module, lr, label):
        if opt is None:
            return torch.optim.Adam(module.parameters(), lr=lr)
        if not isinstance(opt, torch.optim.Adam):
            raise TypeError(f'{label} optimizer must be Adam')
        params = [p for group in opt.param_groups for p in group['params']]
        actual = list(module.parameters())
        if len(params) != len(actual) or any(x is not y for x, y in zip(params, actual)):
            raise ValueError(f'{label} optimizer is not attached to the supplied model')
        if any(not math.isclose(group['lr'], lr, rel_tol=1e-9, abs_tol=0)
               for group in opt.param_groups):
            raise ValueError(f'{label} optimizer LR differs from requested LR')
        return opt

    actor_optimizer = validate_optimizer(actor_optimizer, actor, actor_lr, 'Actor')
    critic_optimizer = validate_optimizer(critic_optimizer, critic, critic_lr, 'Critic')
    original_actor = _snapshot(actor)
    original_critic = _snapshot(critic)
    # Roll back Adam moments and step counters as well as weights on failure.
    original_actor_adam = deepcopy(actor_optimizer.state_dict())
    original_critic_adam = deepcopy(critic_optimizer.state_dict())
    started = perf_counter()
    try:
        actor.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)

        # Exact old-policy likelihood replay; no sampled future actions.
        with torch.enable_grad():
            dry = replay_physical_ppo_dry_run(
                actor=actor, minibatch=minibatch, require_unchanged_policy=True,
                clip_epsilon=clip_epsilon,
                entropy_coefficient=entropy_coefficient,
                kl_limit_per_cell=kl_limit_per_cell,
            )
            if dry.policy.early_stop:
                raise RuntimeError('Pre-update PPO KL budget exceeded')
            actor_objective = dry.policy.policy_loss - dry.policy.entropy_bonus
            if not torch.isfinite(actor_objective).item():
                raise RuntimeError('Nonfinite actor PPO loss')
            actor_objective.backward()
            actor_grad = _finite_nonzero_grad_norm(actor, grad_clip)
            actor_optimizer.step()

            # 21-cell critic: one backward pass at a time so memory does not
            # scale with T * 9 * 21 full-pool autograd graphs.
            full = len(pairs) == t * STATES
            value_loss_sum = 0.
            denom = (t * STATES if full else len(pairs)) * NUM_CELLS * COMPONENTS
            for i, stage in pairs:
                joint = minibatch.frames[i].joint(stage).to(critic_device)
                if not torch.equal(
                    RNetworkV64.value_mask(joint).detach().cpu(),
                    minibatch.value_valid[i, stage].detach().cpu(),
                ):
                    raise ValueError('Critic value padding mask changed')
                pred = critic(joint)
                target = minibatch.value_targets[i, stage].to(critic_device)
                mask = minibatch.value_valid[i, stage].to(critic_device)
                loss = ((pred - target.detach()).square() * mask).sum() / denom
                if not torch.isfinite(loss).item():
                    raise RuntimeError('Nonfinite real-physical critic loss')
                value_loss_sum += float(loss.detach())
                loss.backward()
            critic_grad = _finite_nonzero_grad_norm(critic, grad_clip)
            critic_optimizer.step()

        if not math.isfinite(value_loss_sum):
            raise RuntimeError('Nonfinite cumulative value loss')
        if full and not math.isclose(value_loss_sum, float(dry.reference_value_loss),
                                     rel_tol=5e-4, abs_tol=1e-7):
            raise RuntimeError('Streamed critic loss disagrees with frozen Slice-4 loss')
        actor_changed = _changed(actor, original_actor)
        critic_changed = _changed(critic, original_critic)
        if actor_changed == 0 or critic_changed == 0:
            raise RuntimeError('Optimizer failed to change actor or critic parameters')

        # Verify that the UPDATED actor remains within the original old-policy
        # KL guard; this check does NOT rewrite the old observations or action.
        with torch.no_grad():
            post = replay_physical_ppo_dry_run(
                actor=actor, minibatch=minibatch,
                require_unchanged_policy=False,
                clip_epsilon=clip_epsilon,
                entropy_coefficient=entropy_coefficient,
                kl_limit_per_cell=kl_limit_per_cell,
            )
        post_kl = float(post.policy.approx_kl_per_cell)
        active = minibatch.genuine.to(actor_device)
        max_logp_drift = float((
            post.new_logp[active] - minibatch.old_logp.to(actor_device)[active]
        ).abs().max())
        if (not math.isfinite(post_kl) or post.policy.early_stop or
            not math.isfinite(max_logp_drift) or max_logp_drift > .1):
            raise RuntimeError('Post-update policy drift exceeded guard; rolling back')
        if any(not bool(torch.isfinite(p).all()) for p in (*actor.parameters(), *critic.parameters())):
            raise RuntimeError('Nonfinite parameters after Adam update')
        return RPhysicalPPOFirstUpdate(
            physical_ttis=t,
            genuine_stages=minibatch.active_stage_count,
            critic_stage_forwards=len(pairs),
            actor_loss_before=float(dry.policy.policy_loss.detach()),
            critic_loss_before=value_loss_sum,
            entropy_bonus_before=float(dry.policy.entropy_bonus.detach()),
            actor_gradient_norm=actor_grad,
            critic_gradient_norm=critic_grad,
            actor_changed_tensors=actor_changed,
            critic_changed_tensors=critic_changed,
            post_update_kl_per_cell=post_kl,
            clipped_fraction_after=float(post.policy.clipped_fraction),
            max_actor_stage_logp_change=max_logp_drift,
            seconds=perf_counter() - started,
        )
    except BaseException:
        # Fail closed: this function is atomic with respect to network weights.
        actor.load_state_dict(original_actor)
        critic.load_state_dict(original_critic)
        actor_optimizer.load_state_dict(original_actor_adam)
        critic_optimizer.load_state_dict(original_critic_adam)
        actor.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        raise
