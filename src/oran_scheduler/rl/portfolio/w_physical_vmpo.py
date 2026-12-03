"""W1 bounded REAL physical-return V-MPO actor acceptance (Phase-IV v0.7).

The sampled whole-group decisions and their exact old probabilities are
captured BEFORE the 21-cell PHY. Delayed ACK/deadline rewards, 43 costs/cell,
and scalarized physical GAE come from a completed cohort, never from Q/MCS
predictions. A whole *world physical TTI* is one V-MPO sample: all cells' 18
RBG categorical log probabilities are summed, not treated as 21x18 samples.

This module deliberately does NOT claim the full W learner is finished:
- zero-value baseline is permitted only by an explicit diagnostic flag;
- training a causal 44-component 21-cell V critic and its frozen-bootstrap
  rollout, KL/temperature dual optimizers, multi-epoch minibatches,
  checkpoints/resume and independent Slurm campaigns remain separate gates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

import torch
from torch import nn
from torch.nn import functional as F

from .learning_core import exact_masked_categorical_kl, w_vmpo_objectives
from .physical_returns import completed_cohort_targets, physical_boundary_gae
from .physical_trajectory import (
    COMPONENTS, NUM_CELLS, PortfolioPhysicalTrajectory,
)
from .w_actor import WWholeGroupActor


@dataclass(frozen=True)
class WPhysicalActorBatch:
    """Frozen complete 21-cell physical advantages; one row per world TTI."""
    trajectory: PortfolioPhysicalTrajectory
    decision_ttis: tuple[int, ...]
    scalar_advantages: torch.Tensor  # [N], CPU float64, real 21-cell GAE
    duals: torch.Tensor  # [21,43], frozen
    dual_version: Optional[int]
    physical_ttis: int
    baseline: str
    timely_reward: float  # all world physical feedback reward (scaled bits)


def make_w_physical_actor_batch(
    trajectory: PortfolioPhysicalTrajectory,
    frozen_duals: torch.Tensor,
    *,
    frozen_predecision_values: torch.Tensor | None = None,
    allow_zero_baseline_diagnostic: bool = False,
    trace_lambda: float = 0.95,
) -> WPhysicalActorBatch:
    """Form W's on-policy physical-time GAE targets, never per-RBG rewards.

    For the first *bounded* smoke, the zero-value baseline must be opted into
    explicitly. It is NOT an adequate replacement for the full-pool critic in
    sustained training. When a full frozen value timeline is supplied, use it
    to compute genuine physical-boundary GAE instead.
    """
    if not isinstance(trajectory, PortfolioPhysicalTrajectory) or trajectory.architecture != 'W':
        raise ValueError('W requires a native whole-group physical trajectory')
    targets = completed_cohort_targets(trajectory, frozen_duals)
    num_ttis = len(trajectory.records)
    if frozen_predecision_values is None:
        if not allow_zero_baseline_diagnostic:
            raise ValueError('A frozen 44-component critic timeline is required outside the zero-baseline diagnostic')
        values = torch.zeros(num_ttis + 1, NUM_CELLS, COMPONENTS, dtype=torch.float64)
        baseline = 'explicit-zero-value-diagnostic'
    else:
        values = frozen_predecision_values
        baseline = 'frozen-predecision-44-component-values'
    gae = physical_boundary_gae(targets, values, trace_lambda=trace_lambda)
    # Exclude wholly deterministic world barriers (all-empty/forced schedules)
    # from V-MPO elite sampling. They have no policy likelihood gradient.
    # Their physical feedback STILL enters the full-time GAE and all 21 costs.
    decision_ttis = tuple(
        record.tti_index for record in trajectory.records
        if any(bool(snap.genuine.any()) for snap in record.actors.values())
    )
    if len(decision_ttis) < 2:
        raise ValueError('V-MPO requires at least two distinct actor-controlled physical TTIs')
    if any(not trajectory.records[t].actors for t in decision_ttis):
        raise ValueError('Missing actor decisions in W physical trajectory')
    if any(not (0 <= t < num_ttis) for t in decision_ttis):
        raise ValueError('Nonphysical actor time index')
    advantages = gae.world_advantages[list(decision_ttis)].detach().clone()
    if advantages.shape != (len(decision_ttis),) or not bool(torch.isfinite(advantages).all()):
        raise ValueError('Invalid completed-cohort scalar GAE')
    # No fake reward, privileged next-H, short-rollout "terminal", or future
    # information enters the deployed actor: GAE is an offline training label.
    return WPhysicalActorBatch(
        trajectory=trajectory,
        decision_ttis=decision_ttis,
        scalar_advantages=advantages,
        duals=targets.duals,
        dual_version=targets.dual_version,
        physical_ttis=num_ttis,
        baseline=baseline,
        timely_reward=float(targets.feedback[:, :, 0].sum().item()),
    )


def _whole_world_replay_and_reference_kl(
    actor: WWholeGroupActor,
    reference: WWholeGroupActor,
    batch: WPhysicalActorBatch,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable joint 21-cell trace logp and EXACT masked RBG KL.

    The reference is the SAME frozen actor that generated the trajectories.
    Every saved UE mapping, action and legal group mask must match. We never
    marginalize a native trace through a repaired PHY decision.
    """
    device = next(actor.parameters()).device
    if next(reference.parameters()).device != device:
        raise ValueError('Behavior reference and live W actor must use one device')
    new_world_lps = []
    kl_world = []
    for t in batch.decision_ttis:
        record = batch.trajectory.records[t]
        cell_lps = []
        cell_kls = []
        for cid, snap in sorted(record.actors.items()):
            if snap.architecture != 'W' or snap.observation.tti_index != record.tti_index:
                raise ValueError('Recorded W action/physical TTI mismatch')
            if batch.dual_version is not None and snap.dual_version != batch.dual_version:
                raise ValueError('W frozen dual versions differ')
            obs = snap.observation.to(device)
            trace = snap.native_trace
            legal = trace.legal_masks.to(device)
            actions = trace.actions.to(device).long()
            if legal.shape != (18, 1013) or actions.shape != (18,):
                raise ValueError('W must retain exactly 18 whole-group categorical distributions')
            if not bool(legal.gather(-1, actions[:, None]).all()):
                raise ValueError('Illegal recorded W action')
            # Optional masks are ACTUALLY frozen at action collection; verify
            # live recomputation agrees. No silent mask drift at PPO/MPO replay.
            if not torch.equal(actor.valid_groups(obs), legal):
                raise ValueError('W legal support changed since behavior sampling')
            new_logits = actor.logits(obs)
            new_masked = new_logits.masked_fill(~legal, torch.finfo(new_logits.dtype).min)
            lp = F.log_softmax(new_masked, dim=-1).gather(-1, actions[:, None]).sum()
            with torch.no_grad():
                old_logits = reference.logits(obs)
                old_masked = old_logits.masked_fill(~legal, torch.finfo(old_logits.dtype).min)
                old_lp = F.log_softmax(old_masked, dim=-1).gather(-1, actions[:, None]).sum()
                if not torch.allclose(old_lp.cpu(), snap.old_logp, atol=2e-4, rtol=2e-5):
                    raise ValueError('Frozen W reference does not reproduce recorded behavior logp')
            exact_kl = exact_masked_categorical_kl(old_logits, new_logits, legal).sum()
            cell_lps.append(lp)
            cell_kls.append(exact_kl)
        if not cell_lps:
            raise ValueError('W physical decision TTI must contain a sampled action')
        new_world_lps.append(torch.stack(cell_lps).sum())
        # The documented W M-step budget is ~0.02 nats PER CELL complete
        # trace, not per 21-cell concatenated schedule. Only cells where the
        # actor actually ran contribute to this policy KL denominator.
        kl_world.append(torch.stack(cell_kls).sum())
    return torch.stack(new_world_lps), torch.stack(kl_world)


@dataclass(frozen=True)
class WPhysicalUpdateResult:
    actor_loss: float
    gradient_norm: float
    changed_parameter_tensors: int
    sampled_world_ttis: int
    elite_world_ttis: tuple[int, ...]
    reference_kl_before: float
    reference_kl_after: float
    reward_feedback_sum: float
    postupdate_kl_within_initial_budget: bool
    advantage_std: float
    baseline: str
    learning_source: str = 'real physical ACK/deadline/cost GAE'


def w_physical_vmpo_actor_update(
    *,
    actor: WWholeGroupActor,
    frozen_reference: WWholeGroupActor,
    optimizer: torch.optim.Optimizer,
    batch: WPhysicalActorBatch,
    eta: float = 1.0,
    alpha: float = 0.1,
    max_grad_norm: float = 1.0,
) -> WPhysicalUpdateResult:
    """One bounded true-return W V-MPO actor update, NOT a complete campaign.

    Temperature and KL coefficient are frozen in this *first-update smoke*;
    optimizing those dual variables and the centralized 44-component critic
    remains mandatory before full training. Changes in deployment service are
    evaluated separately, not inferred from parameter updates.
    """
    if not isinstance(actor, WWholeGroupActor) or not isinstance(frozen_reference, WWholeGroupActor):
        raise TypeError('W update requires two independently parameterized W actors')
    if not isinstance(batch, WPhysicalActorBatch):
        raise TypeError('Need completed-cohort physical W batch')
    if not (math.isfinite(eta) and eta > 0 and math.isfinite(alpha) and alpha >= 0
            and math.isfinite(max_grad_norm) and max_grad_norm > 0):
        raise ValueError('Invalid W V-MPO optimizer configuration')
    if any(p.requires_grad for p in frozen_reference.parameters()):
        raise ValueError('Behavior reference must be frozen before W update')
    before = {name: p.detach().clone() for name, p in actor.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    lp, kl = _whole_world_replay_and_reference_kl(actor, frozen_reference, batch)
    if not bool(torch.isfinite(lp).all() and torch.isfinite(kl).all()):
        raise ValueError('Nonfinite W replay/old-policy KL')
    initial_kl = float(kl.detach().mean())
    if initial_kl > 0.02 + 1e-6:
        raise ValueError('First W on-policy acceptance requires unchanged behavior policy')
    adv = batch.scalar_advantages.to(device=lp.device, dtype=lp.dtype)
    sigma = (adv - adv.mean()).square().mean().sqrt()
    objective, _, _, top, weights = w_vmpo_objectives(
        lp, adv, lp.new_tensor(eta), kl, lp.new_tensor(alpha),
        top_fraction=0.5, epsilon_e=0.1,
    )
    if not bool(torch.isfinite(objective)) or not bool(torch.isfinite(weights).all()):
        raise ValueError('Nonfinite W V-MPO objective')
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
    if not bool(torch.isfinite(norm)) or float(norm) <= 0:
        raise ValueError('No finite nonzero W real-return gradient')
    optimizer.step()
    changed = sum(not torch.equal(before[name], p.detach()) for name, p in actor.named_parameters())
    if not changed:
        raise RuntimeError('W optimizer did not modify any actor parameter')
    with torch.no_grad():
        _, after_kl = _whole_world_replay_and_reference_kl(actor, frozen_reference, batch)
        mean_kl = float(after_kl.mean())
    if not math.isfinite(mean_kl) or mean_kl < -1e-5:
        raise ValueError('Invalid W postupdate exact categorical KL')
    return WPhysicalUpdateResult(
        actor_loss=float(objective.detach()), gradient_norm=float(norm),
        changed_parameter_tensors=changed, sampled_world_ttis=len(batch.decision_ttis),
        elite_world_ttis=tuple(batch.decision_ttis[i] for i in top.detach().cpu().tolist()),
        reference_kl_before=initial_kl, reference_kl_after=mean_kl,
        reward_feedback_sum=batch.timely_reward,
        postupdate_kl_within_initial_budget=(mean_kl <= 0.02 + 1e-6),
        advantage_std=float(sigma),
        baseline=batch.baseline,
    )
