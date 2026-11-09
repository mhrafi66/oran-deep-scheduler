"""Architecture R / Slice 5D2B: replayable real-physical PPO minibatches.

Joins immutable physical-time GAE targets to ONLY the recorded stochastic
actor decisions. Forced HARQ-only stages, silent cells, warmup, and drain
never turn into fake policy samples. This module does not update weights.

A dry run recomputes *actual conditional actor log probabilities* from saved
causal observations and action choices and evaluates the pre-existing Slice 4
PPO/value losses. Whole-physical-TTI normalization is left unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, STAGES, M
from oran_scheduler.rl.phase6_r_network_critic import NUM_CELLS
from oran_scheduler.rl.phase6_r_physical_trajectory import RPhysicalTrajectory
from oran_scheduler.rl.phase6_r_physical_values import RPhysicalCriticFrame, RPhysicalCriticTargets
from oran_scheduler.rl.phase6_r_prefix_ppo import (
    COMPONENTS, STATES, RPPOMetrics, prefix_ppo_loss, component_value_loss,
)


@dataclass(frozen=True)
class RPhysicalPPOMinibatch:
    """Frozen batch spanning every value-bearing physical TTI (not only actions)."""
    timeline: tuple[int, ...]
    frames: tuple[RPhysicalCriticFrame, ...]
    old_logp: torch.Tensor       # [T,8,21]
    genuine: torch.Tensor        # [T,8,21] - deterministic/absent = False
    scalar_advantage: torch.Tensor  # [T,8] scalarized physical-time GAE
    value_targets: torch.Tensor  # [T,9,21,44]
    value_valid: torch.Tensor    # [T,9,21,44]
    frozen_values: torch.Tensor  # [T,9,21,44] for reference-only value loss
    feedback: torch.Tensor       # [T,21,44], inclusive of delayed ACK/drain
    actor_presence: torch.Tensor  # [T,21]

    @property
    def active_stage_count(self) -> int:
        return int(self.genuine.sum().item())


def prepare_physical_ppo_minibatch(*, trajectory: RPhysicalTrajectory,
                                   frames: Sequence[RPhysicalCriticFrame],
                                   prepared: RPhysicalCriticTargets) -> RPhysicalPPOMinibatch:
    """Reject any missing or mismatched physical time, actor, or GAE evidence."""
    if not isinstance(trajectory, RPhysicalTrajectory) or not trajectory.terminal:
        raise ValueError('Full terminal physical trajectory required')
    if not isinstance(prepared, RPhysicalCriticTargets):
        raise TypeError('Real frozen critic/GAE targets required')
    timeline = tuple(range(1, len(trajectory.records)))
    if not timeline or prepared.physical_ttis != timeline or len(frames) != len(timeline):
        raise ValueError('Critic/minibatch must retain every post-warmup physical TTI')
    if tuple(f.tti_index for f in frames) != timeline:
        raise ValueError('Causal frames must align with exact physical TTIs')
    t = len(timeline)
    if (prepared.old_logp.shape != (t, STAGES, NUM_CELLS) or
        prepared.genuine.shape != (t, STAGES, NUM_CELLS) or
        prepared.genuine.dtype != torch.bool or
        prepared.scalar_advantages.shape != (t, STAGES) or
        prepared.frozen_values.shape != (t, STATES, NUM_CELLS, COMPONENTS) or
        prepared.value_valid.shape != (t, STATES, NUM_CELLS, COMPONENTS) or
        prepared.value_valid.dtype != torch.bool or
        prepared.temporal.returns.shape != (t, STATES, NUM_CELLS, COMPONENTS) or
        prepared.temporal.physical_feedback.shape != (t, NUM_CELLS, COMPONENTS)):
        raise ValueError('Incorrect physical-PPO tensor dimensions or masks')
    if not prepared.temporal.terminal or prepared.temporal.advantages.requires_grad:
        raise ValueError('Require terminal, frozen physical-time GAE')
    if any(tensor.requires_grad for tensor in (prepared.old_logp,
            prepared.scalar_advantages, prepared.frozen_values,
            prepared.temporal.returns)):
        raise ValueError('Old policy evidence and critic targets must be frozen')
    if any(not torch.isfinite(x).all() for x in (
            prepared.old_logp, prepared.scalar_advantages,
            prepared.frozen_values, prepared.temporal.returns)):
        raise ValueError('Nonfinite frozen PPO evidence')
    if not torch.allclose(prepared.temporal.physical_feedback,
                          trajectory.physical_feedback[1:].to(prepared.temporal.physical_feedback)):
        raise ValueError('Critic targets have altered physical feedback')
    presence = torch.zeros(t, NUM_CELLS, dtype=torch.bool)
    for i, (tti, frame) in enumerate(zip(timeline, frames)):
        physical = trajectory.at(tti)
        if set(frame.actors) != set(physical.actors):
            raise ValueError('Critic frame and physical rollout disagree on actor presence')
        for c, record in physical.actors.items():
            presence[i, c] = True
            if (record is not frame.actors[c] and
                (not torch.equal(record.actions, frame.actors[c].actions) or
                 not torch.equal(record.old_stage_logp, frame.actors[c].old_stage_logp))):
                raise ValueError('Different actor action/likelihood in critic frame')
            if not torch.equal(record.genuine, record.legal_masks[:, :, 1:].any(dim=(1,2))):
                raise ValueError('Recorded genuine mask does not match causal action legality')
            if not torch.equal(prepared.genuine[i, :, c].cpu(), record.genuine):
                raise ValueError('PPO stage mask mismatches actual legality of action')
            if not torch.allclose(prepared.old_logp[i, :, c].cpu(),
                                  record.old_stage_logp, atol=1e-6, rtol=1e-6):
                raise ValueError('PPO old log probability differs from frozen action')
            if not torch.equal(record.legal_masks.gather(
                    -1, record.actions.long().unsqueeze(-1)).squeeze(-1),
                    torch.ones(STAGES, M, dtype=torch.bool)):
                raise ValueError('Old action is illegal in saved mask')
        for c in set(range(NUM_CELLS)) - set(physical.actors):
            if prepared.genuine[i, :, c].any() or prepared.old_logp[i, :, c].abs().max() > 1e-8:
                raise ValueError('Silent cell/drain must not create fake actor samples')
    return RPhysicalPPOMinibatch(
        timeline, tuple(frames), prepared.old_logp.detach().clone(),
        prepared.genuine.detach().clone(),
        prepared.scalar_advantages.detach().clone(),
        prepared.temporal.returns.detach().clone(),
        prepared.value_valid.detach().clone(),
        prepared.frozen_values.detach().clone(),
        prepared.temporal.physical_feedback.detach().clone(), presence,
    )


@dataclass(frozen=True)
class RPhysicalPPODryRun:
    policy: RPPOMetrics
    reference_value_loss: torch.Tensor
    new_logp: torch.Tensor       # [T,8,21] differentiable
    entropy: torch.Tensor        # [T,8,21] differentiable
    replayed_actor_cells: int


def replay_physical_ppo_dry_run(*, actor: RRelationalActor,
                                 minibatch: RPhysicalPPOMinibatch,
                                 require_unchanged_policy: bool = True,
                                 clip_epsilon: float = .1,
                                 entropy_coefficient: float = .001,
                                 kl_limit_per_cell: float = .02) -> RPhysicalPPODryRun:
    """Numerical PPO baseline, *without* an optimizer or critic weight update.

    Does NOT discard drain TTIs when calling the existing Slice-4 objective.
    An inactive/stage-forced position contributes exactly zero to policy loss.
    For a frozen original actor, every genuine old/new logp must match.
    """
    if not isinstance(actor, RRelationalActor):
        raise TypeError('Expected Architecture R actor')
    device = next(actor.parameters()).device
    dtype = next(actor.parameters()).dtype
    if dtype != torch.float32:
        raise ValueError('Actor must be float32')
    timeline = minibatch.timeline
    if minibatch.old_logp.shape != (len(timeline), STAGES, NUM_CELLS):
        raise ValueError('Minibatch shape not valid for actor replay')
    new_logp = torch.zeros_like(minibatch.old_logp, device=device, dtype=dtype)
    entropy = torch.zeros_like(new_logp)
    actor_cells = 0
    for i, frame in enumerate(minibatch.frames):
        if frame.tti_index != timeline[i]:
            raise ValueError('Replayed frame TTI mismatch')
        for c, old in frame.actors.items():
            actor_cells += 1
            obs = old.observation.to(device)
            replay = actor.rollout(obs, actions=old.actions.to(device))
            if not torch.equal(replay.legal_masks.detach().cpu(), old.legal_masks):
                raise ValueError('Replay legality differs from causal old action')
            found_genuine = replay.legal_masks[:, :, 1:].any(dim=(1,2))
            if not torch.equal(found_genuine.detach().cpu(), old.genuine):
                raise ValueError('Replay stochastic stage mask differs')
            new_logp[i, :, c] = replay.stage_logp
            entropy[i, :, c] = replay.stage_entropy
    old_logp = minibatch.old_logp.to(device, dtype=dtype)
    genuine = minibatch.genuine.to(device)
    if require_unchanged_policy and not torch.allclose(
            new_logp[genuine], old_logp[genuine], atol=2e-4, rtol=1e-5):
        raise ValueError('Frozen actor replay diverged from old policy: not a zero-update dry run')
    policy = prefix_ppo_loss(
        current_logp=new_logp, old_logp=old_logp, entropy=entropy,
        genuine=genuine, scalar_advantage=minibatch.scalar_advantage.to(device,dtype=dtype),
        clip_epsilon=clip_epsilon, entropy_coefficient=entropy_coefficient,
        kl_limit_per_cell=kl_limit_per_cell,
    )
    value = component_value_loss(
        current_values=minibatch.frozen_values.to(device,dtype=dtype),
        frozen_targets=minibatch.value_targets.to(device,dtype=dtype),
        valid=minibatch.value_valid.to(device),
    )
    if not all(torch.isfinite(v).item() for v in (
            policy.policy_loss, policy.entropy_bonus, policy.approx_kl_per_cell,
            policy.clipped_fraction, value)):
        raise ValueError('Nonfinite physical PPO dry-run loss')
    return RPhysicalPPODryRun(policy, value.detach(), new_logp, entropy, actor_cells)
