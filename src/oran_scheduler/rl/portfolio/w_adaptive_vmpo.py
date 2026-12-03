"""Phase IV W1: adaptive V-MPO E/M duals on REAL physical-time trajectories.

Small, auditable update unit for a *fresh* completed physical cohort. The
reference policy is frozen from the actor that generated the cohort; the
critic's pre-rollout predictions are frozen by WPhysicalActorBatch. Neither
E-step temperature fitting nor KL-multiplier adaptation is PPO or off-policy
replay. Uses one all-cell complete world action per physical TTI.

This is NOT full constrained W training: UE/class multipliers are still frozen
at zero in the accompanying v0.9 diagnostic driver. The driver does not claim
end-to-end QoS optimization, full-size deployments or final hyperparameter
schedules. Those require additional source/physical gates.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .learning_core import w_vmpo_objectives
from .w_actor import WWholeGroupActor
from .w_physical_vmpo import (
    WPhysicalActorBatch, _whole_world_replay_and_reference_kl,
)


def _inverse_softplus(x: float) -> float:
    if not math.isfinite(x) or x <= 0.:
        raise ValueError('Positive finite dual initialization required')
    return x + math.log(-math.expm1(-x))


class WAdaptiveVMPOPrices(nn.Module):
    """Positive E-step temperature eta and projected nonnegative KL price alpha.

    eta minimizes eta*(eps_E + logmeanexp(elite A / eta)). The actor receives
    detached elite weights. alpha minimizes alpha*(eps_KL - measured_KL), which
    is gradient ascent on the KL constraint after the *new* actor is measured.
    The value and service-cost duals are separate and never confused here.
    """

    def __init__(self, *, eta_init: float = 1., alpha_init: float = .1,
                 epsilon_e: float = .1, epsilon_kl: float = .42):
        super().__init__()
        if not (math.isfinite(epsilon_e) and epsilon_e > 0
                and math.isfinite(epsilon_kl) and epsilon_kl > 0):
            raise ValueError('Both V-MPO KL budgets must be positive finite values')
        self.epsilon_e = float(epsilon_e)
        self.epsilon_kl = float(epsilon_kl)
        self.raw_eta = nn.Parameter(torch.tensor(_inverse_softplus(eta_init), dtype=torch.float32))
        if not math.isfinite(alpha_init) or alpha_init < 0:
            raise ValueError('Nonnegative finite alpha initialization required')
        # Historical parameter name; v2 stores alpha itself, not softplus(alpha).
        self.raw_alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def eta(self) -> torch.Tensor:
        return F.softplus(self.raw_eta) + 1e-6

    def alpha(self) -> torch.Tensor:
        return self.raw_alpha.clamp_min(0.)

    def temperature_loss(self, frozen_advantages: torch.Tensor) -> torch.Tensor:
        a = frozen_advantages.detach().to(device=self.raw_eta.device, dtype=self.raw_eta.dtype)
        if a.ndim != 1 or a.numel() < 2 or not bool(torch.isfinite(a).all()):
            raise ValueError('Temperature requires >=2 finite physical advantage samples')
        centered = a - a.mean()
        std = centered.square().mean().sqrt()
        if float(std) <= 1e-8:
            raise ValueError('No real physical return contrast for V-MPO E-step')
        a = centered / std
        elite = torch.topk(a, math.ceil(a.numel() * .5), sorted=True).values
        eta = self.eta()
        return eta * (self.epsilon_e + torch.logsumexp(elite / eta, dim=0)
                      - math.log(elite.numel()))

    def multiplier_loss(self, measured_reference_kl: torch.Tensor) -> torch.Tensor:
        kl = measured_reference_kl.detach().to(device=self.raw_alpha.device,
                                                dtype=self.raw_alpha.dtype)
        if kl.numel() != 1 or not bool(torch.isfinite(kl).all()) or float(kl) < -1e-5:
            raise ValueError('Invalid physical reference KL for alpha adaptation')
        return self.alpha() * (self.epsilon_kl - kl)

    @torch.no_grad()
    def clamp_parameters_(self):
        # Numerical safeguard; positive support is imposed by softplus above.
        self.raw_eta.clamp_(-12., 12.)
        self.raw_alpha.clamp_(min=0.)


@dataclass(frozen=True)
class WAdaptiveStepResult:
    accepted: bool
    actor_loss: float
    actor_gradient_norm: float
    actor_changed_tensors: int
    reference_kl_before: float
    reference_kl_after: float
    eta_before: float
    eta_after: float
    alpha_before: float
    alpha_after: float
    e_step_dual_loss: float
    kl_dual_loss: float
    advantage_std: float
    elite_world_ttis: tuple[int, ...]
    physical_world_ttis: int
    baseline: str


def w_adaptive_vmpo_step(*, actor: WWholeGroupActor,
                         reference: WWholeGroupActor,
                         actor_optimizer: torch.optim.Optimizer,
                         prices: WAdaptiveVMPOPrices,
                         eta_optimizer: torch.optim.Optimizer,
                         alpha_optimizer: torch.optim.Optimizer,
                         batch: WPhysicalActorBatch,
                         max_grad_norm: float = 1., eta_steps: int = 10) -> WAdaptiveStepResult:
    """One bounded on-policy W update; adapt eta/alpha with separate optimizers.

    Restores *both* actor weights and actor-optimizer moments if measured
    reference KL exceeds the configured per-cell trust budget. The reference
    must match the generating policy (native trace replay is fail-closed).
    """
    if not isinstance(actor, WWholeGroupActor) or not isinstance(reference, WWholeGroupActor):
        raise TypeError('W adaptive update requires whole-group actor pair')
    if not isinstance(prices, WAdaptiveVMPOPrices) or not isinstance(batch, WPhysicalActorBatch):
        raise TypeError('W adaptive update requires frozen cohort and V-MPO prices')
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError('The generating behavior policy must be frozen')
    if eta_steps != 10:
        raise ValueError('W requires ten temperature-dual steps per update')
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('Invalid W actor gradient norm cap')
    if next(actor.parameters()).device != prices.raw_eta.device:
        raise ValueError('W actor and adaptive duals must use same device')

    prior_parameters = {k: t.detach().clone() for k,t in actor.state_dict().items()}
    prior_optimizer = copy.deepcopy(actor_optimizer.state_dict())
    eta_before, alpha_before = float(prices.eta().detach()), float(prices.alpha().detach())
    advantages = batch.scalar_advantages.to(device=prices.raw_eta.device, dtype=torch.float32)
    if float((advantages-advantages.mean()).square().mean().sqrt()) <= 1e-8:
        raise ValueError('No real physical advantage contrast; cannot perform W V-MPO update')
    old_adv_std = float((advantages-advantages.mean()).square().mean().sqrt())

    # FAIL CLOSED before modifying any optimizer: a fresh cohort MUST have
    # a reference that reproduces its recorded native decisions.
    actor_optimizer.zero_grad(set_to_none=True)
    logp, kl = _whole_world_replay_and_reference_kl(actor, reference, batch)
    kl_before = float(kl.detach().mean())
    if not math.isfinite(kl_before) or kl_before > prices.epsilon_kl:
        raise ValueError('W actor exceeds frozen-reference KL budget before fitting')

    # E-step dual minimization uses ONLY the frozen physical advantages.
    for _ in range(eta_steps):
        eta_optimizer.zero_grad(set_to_none=True)
        e_loss = prices.temperature_loss(advantages)
        if not bool(torch.isfinite(e_loss)):
            raise ValueError('Nonfinite W temperature objective')
        e_loss.backward()
        if not bool(torch.isfinite(prices.raw_eta.grad).all()):
            raise ValueError('Nonfinite W temperature gradient')
        eta_optimizer.step()
        prices.clamp_parameters_()

    # M-step: joint logp of complete 21-cell world action per physical TTI;
    # KL is the sum of exact old-vs-new band/cell categorical KLs per world TTI.
    loss, _, _, top, weights = w_vmpo_objectives(
        logp, advantages.to(logp.dtype), prices.eta().detach(), kl,
        prices.alpha().detach(), top_fraction=.5, epsilon_e=prices.epsilon_e,
    )
    if not bool(torch.isfinite(loss) and torch.isfinite(weights).all()):
        raise ValueError('Nonfinite W M-step objective')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
    if not bool(torch.isfinite(norm)) or float(norm) <= 0:
        raise ValueError('No real-return W actor gradient')
    actor_optimizer.step()
    changed = sum(not torch.equal(prior_parameters[k],t.detach())
                  for k,t in actor.state_dict().items())
    if not changed:
        raise RuntimeError('V-MPO actor did not update parameters')
    try:
        with torch.no_grad():
            _, after_kls = _whole_world_replay_and_reference_kl(actor, reference, batch)
            new_kl = float(after_kls.mean())
    except Exception:
        actor.load_state_dict(prior_parameters)
        actor_optimizer.load_state_dict(prior_optimizer)
        raise
    if not math.isfinite(new_kl) or new_kl < -1e-5:
        actor.load_state_dict(prior_parameters)
        actor_optimizer.load_state_dict(prior_optimizer)
        raise ValueError('Invalid W updated exact reference KL; actor and optimizer restored')
    accepted = new_kl <= prices.epsilon_kl + 1e-6
    if not accepted:
        actor.load_state_dict(prior_parameters)
        actor_optimizer.load_state_dict(prior_optimizer)
        changed = 0

    # Constraint dual minimization = ascent for KL > budget. Its measured
    # input is *not* differentiated through the actor or reference.
    # Canonical projected ascent, not Adam in a transformed coordinate.
    # The legacy optimizer argument is retained for old driver call signatures;
    # its state remains empty and it never updates alpha in this routine.
    a_loss = prices.multiplier_loss(torch.tensor(new_kl, device=prices.raw_alpha.device))
    with torch.no_grad():
        prices.raw_alpha.add_(.01 * (new_kl - prices.epsilon_kl)).clamp_(min=0.)

    return WAdaptiveStepResult(
        accepted=accepted, actor_loss=float(loss.detach()),
        actor_gradient_norm=float(norm.detach()), actor_changed_tensors=changed,
        reference_kl_before=kl_before, reference_kl_after=new_kl,
        eta_before=eta_before, eta_after=float(prices.eta().detach()),
        alpha_before=alpha_before, alpha_after=float(prices.alpha().detach()),
        e_step_dual_loss=float(e_loss.detach()), kl_dual_loss=float(a_loss.detach()),
        advantage_std=old_adv_std,
        elite_world_ttis=tuple(batch.decision_ttis[i] for i in top.detach().cpu().tolist()),
        physical_world_ttis=batch.physical_ttis, baseline=batch.baseline,
    )
