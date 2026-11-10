"""Isolated active-cell advantage treatment for the 3-cell R PPO experiment.

This is a controlled *alternative actor estimator*, not a change to the
physical simulator, GAE, critic objective, or 21-cell network definition.
It keeps the on-policy trajectory, original action likelihoods, legal masks,
and value targets frozen.  Normalization is restricted to genuinely sampled
actor stages; inactive/drain stages are precisely zero.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from oran_scheduler.rl.phase6_r_physical_minibatch import RPhysicalPPOMinibatch
from oran_scheduler.rl.phase6_r_prefix_ppo import STAGES, STATES, COMPONENTS
from oran_scheduler.rl.phase6_r_network_critic import NUM_CELLS


def active_centered_actor_credit(
    minibatch: RPhysicalPPOMinibatch,
    *,
    active_cells: int,
    min_scale: float = 1e-6,
) -> tuple[RPhysicalPPOMinibatch, dict[str, float | int]]:
    """Replace only scalar actor advantages using reward-GAE on active cells.

    Center and standardize over time/stages with >=1 *genuine* actor cell,
    not over warmup, drain, deterministic-only or silent-cell positions.
    All acting cells share the active-cell global reward advantage; this does
    not pretend to provide cell-specific or UE-specific counterfactual credit.
    """
    if not isinstance(minibatch, RPhysicalPPOMinibatch):
        raise TypeError('Expected frozen R physical minibatch')
    if type(active_cells) is not int or not 1 <= active_cells <= NUM_CELLS:
        raise ValueError('active_cells must be in [1, 21]')
    if not isinstance(min_scale, (int, float)) or not 0 < min_scale < 1:
        raise ValueError('Invalid min_scale')
    t = len(minibatch.timeline)
    expected = (t, STATES, NUM_CELLS, COMPONENTS)
    if (minibatch.value_targets.shape != expected or
        minibatch.frozen_values.shape != expected or
        minibatch.genuine.shape != (t, STAGES, NUM_CELLS) or
        minibatch.genuine.dtype != torch.bool or
        minibatch.actor_presence.shape != (t, NUM_CELLS)):
        raise ValueError('Physical time, masks or value tensors have wrong shape')
    if bool(minibatch.genuine[:, :, active_cells:].any()) or bool(
            minibatch.actor_presence[:, active_cells:].any()):
        raise ValueError('Genuine actions in cells excluded from actor credit')
    if any(x.requires_grad for x in (minibatch.value_targets,
                                     minibatch.frozen_values,
                                     minibatch.scalar_advantage)):
        raise ValueError('Frozen value targets and scalar advantages required')
    if not torch.isfinite(minibatch.value_targets).all() or not torch.isfinite(minibatch.frozen_values).all():
        raise ValueError('Nonfinite critic targets/values')

    with torch.no_grad():
        # returns - frozen_values = already computed physical-time GAE.
        # Reward component 0, no reinterpretation of 43 cost heads.
        raw = (
            minibatch.value_targets[:, :STAGES, :active_cells, 0]
            - minibatch.frozen_values[:, :STAGES, :active_cells, 0]
        ).mean(dim=-1)
        acting = minibatch.genuine.any(dim=-1)
        n = int(acting.sum().item())
        if n < 2:
            raise ValueError('At least two genuinely acting stages required')
        selected = raw[acting]
        mean = selected.mean()
        sd = selected.std(unbiased=False)
        if not bool(torch.isfinite(sd)) or not bool(sd > min_scale):
            raise ValueError('Uninformative actor advantages: cannot standardize')
        corrected = torch.zeros_like(raw)
        corrected[acting] = (selected - mean) / sd
        if not torch.isfinite(corrected).all():
            raise ValueError('Nonfinite corrected actor advantages')
        # Unlike the legacy routine, all phantom drain stages exactly zero.
        assert not bool(corrected[~acting].any())
        assert bool((corrected[acting] > 0).any()) and bool((corrected[acting] < 0).any())
        result = replace(minibatch, scalar_advantage=corrected.detach().clone())
        stats = {
            'genuine_actor_stages': n,
            'raw_mean': float(mean.item()),
            'raw_std': float(sd.item()),
            'corrected_mean': float(corrected[acting].mean().item()),
            'corrected_std': float(corrected[acting].std(unbiased=False).item()),
            'corrected_positive_stages': int((corrected[acting] > 0).sum().item()),
            'corrected_negative_stages': int((corrected[acting] < 0).sum().item()),
            'inactive_exact_zero_stages': int((~acting).sum().item()),
        }
        return result, stats
