"""Completed-cohort physical-time return targets from native portfolio evidence.

This is a *training-only* target boundary shared by five distinct learners,
NOT a generic PPO trainer. S consumes one-step 21-cell replay for twin joint-Q;
W consumes on-policy physical advantages for V-MPO; X/T need additional
prefix-state baselines for their PPO; P needs an independent causal teacher.

One physical world TTI is one step: no discount or reward between internal
RBG, bundle, or shortlist construction decisions. All 21 cells (including
quiet cells) stay in the network reduction. Feedback is credited only at the
world barrier where its ACK/deadline event becomes observable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .physical_trajectory import (
    COMPONENTS, NUM_CELLS, PortfolioPhysicalTrajectory,
)
from .learning_core import network_lagrangian
from oran_scheduler.simulator.phase4_objective import SCALE_BITS


@dataclass(frozen=True)
class CompletedCohortTargets:
    """Training-only target snapshot; NEVER use future returns as actor inputs.

    feedback[t,c,k]         Actual post-barrier feedback: k=0 useful reward,
                            k=1..43 original-demand cost components.
    component_returns[t,c,k] Undiscounted physical reward/cost-to-go, t..end.
    world_lagrangian[t]     Mean over all 21 cells of frozen-dual step reward.
    world_returns[t]        Exact undiscounted network Lagrangian-to-go.
    actor_presence[t,c]     Which cells took native stochastic traces at t.
    """
    feedback: torch.Tensor
    component_returns: torch.Tensor
    world_lagrangian: torch.Tensor
    world_returns: torch.Tensor
    actor_presence: torch.Tensor
    duals: torch.Tensor
    dual_version: int | None
    initialization_feedback: torch.Tensor | None = None

    @property
    def cohort_components(self):
        initial = torch.zeros_like(self.feedback[0]) if self.initialization_feedback is None else self.initialization_feedback
        return initial + self.feedback.sum(0)


def _checked_feedback(trajectory: PortfolioPhysicalTrajectory) -> torch.Tensor:
    if not isinstance(trajectory, PortfolioPhysicalTrajectory):
        raise TypeError('Expected native portfolio physical trajectory')
    if not trajectory.records or not trajectory.terminal:
        raise ValueError('Cannot compute completed-cohort returns before terminal ACK/deadline drain')
    if any(r.terminated for r in trajectory.records[:-1]):
        raise ValueError('Premature terminal barrier inside trajectory')
    if any(r.tti_index != i for i, r in enumerate(trajectory.records)):
        raise ValueError('Missing or reordered physical TTI')
    raw = trajectory.physical_feedback.detach().to(device='cpu', dtype=torch.float64).clone()
    if raw.ndim != 3 or raw.shape[1:] != (NUM_CELLS, COMPONENTS):
        raise ValueError('Expected all-cell [physical_TTI,21,44] feedback')
    if not bool(torch.isfinite(raw).all()):
        raise ValueError('Nonfinite packet/constraint feedback')
    return raw


def completed_cohort_targets(
    trajectory: PortfolioPhysicalTrajectory, frozen_duals: torch.Tensor,
) -> CompletedCohortTargets:
    """Compute exact finite-cohort MC targets after full ACK/deadline drain.

    Duals must remain frozen for the *whole* collected policy-update block.
    The snapshot is a differentiability barrier: targets cannot backpropagate
    into live multipliers or simulated feedback.
    """
    feedback = _checked_feedback(trajectory)
    if not isinstance(frozen_duals, torch.Tensor):
        raise TypeError('Expected frozen dual tensor')
    if frozen_duals.shape != (NUM_CELLS, COMPONENTS - 1):
        raise ValueError('Need 43 original-demand dual multipliers per physical cell')
    lam = frozen_duals.detach().to(device='cpu', dtype=torch.float64).clone()
    if not bool(torch.isfinite(lam).all()) or bool((lam < 0).any()):
        raise ValueError('Dual multipliers must be finite and nonnegative')

    versions = {
        decision.dual_version
        for record in trajectory.records
        for decision in record.actors.values()
    }
    if len(versions) > 1:
        raise ValueError('Dual version changed within completed cohort')
    version = next(iter(versions)) if versions else None

    returns = torch.empty_like(feedback)
    running = torch.zeros_like(feedback[0])
    for t in range(len(trajectory.records) - 1, -1, -1):
        running = running + feedback[t]
        returns[t] = running

    net_step = network_lagrangian(feedback[:, :, 0], feedback[:, :, 1:], lam)
    net_returns = torch.flip(torch.cumsum(torch.flip(net_step, dims=(0,)), dim=0), dims=(0,))
    # Verify scalarization commutes with finite-horizon return addition.
    net_from_components = network_lagrangian(returns[:, :, 0], returns[:, :, 1:], lam)
    if not torch.allclose(net_returns, net_from_components, atol=1e-10, rtol=1e-10):
        raise ArithmeticError('Network returns and component totals disagree')
    return CompletedCohortTargets(
        feedback=feedback, component_returns=returns,
        world_lagrangian=net_step, world_returns=net_returns,
        actor_presence=trajectory.actor_presence.detach().cpu().clone(),
        duals=lam, dual_version=version,
        initialization_feedback=(None if trajectory.initialization_feedback is None
                                 else trajectory.initialization_feedback.detach().cpu().double().clone()),
    )


@dataclass(frozen=True)
class PhysicalBoundaryGAE:
    """Whole-physical-TTI component advantages and critic targets.

    This is NOT X/R/T's pre-prefix baseline; those require their own value
    predictions at each internal decision, with no physical clock advance.
    """
    component_advantages: torch.Tensor  # [T,21,44]
    component_value_targets: torch.Tensor  # [T,21,44]
    world_advantages: torch.Tensor  # [T], all-cell scalarized


def physical_boundary_gae(
    targets: CompletedCohortTargets,
    predecision_values: torch.Tensor,
    *,
    trace_lambda: float = 0.95,
) -> PhysicalBoundaryGAE:
    """Compute component GAE with gamma_phys=1; terminal value must be zero.

    predecision_values[t] is V(causal history BEFORE world barrier t).
    predecision_values[T] is the terminal bootstrap V=0; require T+1 rows.
    This function cannot turn a rollout truncation into a true terminal.
    """
    if not isinstance(targets, CompletedCohortTargets):
        raise TypeError('Expected completed cohort targets')
    if not 0 <= trace_lambda <= 1:
        raise ValueError('Physical GAE trace factor must be between 0 and 1')
    if not isinstance(predecision_values, torch.Tensor):
        raise TypeError('Expected predecision critic predictions')
    feedback = targets.feedback
    if predecision_values.shape != (feedback.shape[0] + 1, NUM_CELLS, COMPONENTS):
        raise ValueError('Critic needs [physical_TTIs+1,21,44] predecision values')
    values = predecision_values.detach().to(device='cpu', dtype=torch.float64).clone()
    if not bool(torch.isfinite(values).all()):
        raise ValueError('Critic values contain NaN or Inf')
    if not bool((values[-1] == 0).all()):
        raise ValueError('Completed cohort requires zero postterminal bootstrap')
    from .numerical_targets import physical_component_gae
    advantages_np, targets_np = physical_component_gae(
        feedback.numpy(), values.numpy(), trace_lambda=trace_lambda, terminal=True)
    advantages = torch.from_numpy(advantages_np)
    value_targets = torch.from_numpy(targets_np)
    world_advantages = network_lagrangian(
        advantages[:, :, 0], advantages[:, :, 1:], targets.duals,
    )
    return PhysicalBoundaryGAE(advantages, value_targets, world_advantages)


def assert_original_packet_reward_reconciles(
    targets: CompletedCohortTargets, timely_original_bytes: int,
) -> None:
    """Fail closed if confirmed timely packet bytes and causal ACK reward differ.

    The corrected Phase-IV objective credits original bytes only once, in bits
    divided by SCALE_BITS, on the feedback-arrival physical barrier. This
    check is a post-cohort diagnostic, NEVER an actor input.
    """
    if not isinstance(targets, CompletedCohortTargets):
        raise TypeError('Expected completed physical-cohort targets')
    if type(timely_original_bytes) is not int or timely_original_bytes < 0:
        raise ValueError('Timely original bytes must be a nonnegative integer')
    observed = float(targets.cohort_components[:, 0].sum())
    expected = 8.0 * timely_original_bytes / SCALE_BITS
    if not torch.isclose(
        torch.tensor(observed, dtype=torch.float64),
        torch.tensor(expected, dtype=torch.float64),
        atol=1e-10, rtol=1e-10,
    ).item():
        raise ValueError(
            f'Original packet reward/ledger mismatch: {observed} vs {expected}'
        )
