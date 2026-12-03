"""Shared strict categorical and physical-allocation contracts, 10 UEs x 18 RBGs.

Action score tensors in this package are TRAINING TRACE probabilities. They are
not the marginalized probabilities of a PHY allocation after HARQ reservation.
"""
from dataclasses import dataclass, field
import torch
from torch.nn import functional as F
from oran_scheduler.schedulers.allocation import CellAllocation, validate_cell_allocation
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision


@dataclass(frozen=True)
class PortfolioTrace:
    logp: torch.Tensor
    entropy: torch.Tensor
    allocation: CellAllocation
    decision: DownlinkSchedulingDecision
    actions: torch.Tensor
    legal_masks: torch.Tensor
    component_logps: torch.Tensor
    categorical_logits: torch.Tensor | None = field(default=None, kw_only=True)


def masked_choice(logits, legal, action=None, *, greedy=False, generator=None):
    """Exact categorical over legal indices; never renormalize over invalid entries."""
    if logits.shape != legal.shape or legal.dtype != torch.bool:
        raise ValueError('Categorical logits/legal masks disagree')
    if not bool(legal.any(-1).all()):
        raise ValueError('Empty legal support')
    if not bool(torch.isfinite(logits).all()):
        raise ValueError('NaN/Inf logits')
    z = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
    lp = F.log_softmax(z, -1)
    probs = lp.exp()
    if action is None:
        if greedy:
            action = z.argmax(-1)
        else:
            action = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1,
                                       generator=generator).reshape(probs.shape[:-1])
    if action.shape != legal.shape[:-1] or action.dtype not in (torch.int32, torch.int64):
        raise ValueError('Replay shape/dtype mismatch')
    if bool(((action < 0) | (action >= logits.size(-1))).any()) or not bool(
            legal.gather(-1, action.long().unsqueeze(-1)).all()):
        raise ValueError('Illegal replay/sample')
    logp = lp.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * lp.masked_fill(~legal, 0.)).sum(-1)
    return action.long(), logp, entropy


def incidence_to_allocation(used: torch.Tensor, candidate_ids):
    """Convert exact binary MU group incidence [18,10] to canonical [8,18]."""
    if used.shape != (18, 10) or used.dtype != torch.bool:
        raise ValueError('Expected binary [18,10] membership')
    raw = torch.full((8,18), -1, dtype=torch.long, device=used.device)
    for m in range(18):
        indices = torch.where(used[m])[0]
        if len(indices) > 8:
            raise ValueError('More than eight UEs on one RBG')
        raw[:len(indices),m] = indices
    allocation = CellAllocation(raw)
    validate_cell_allocation(allocation,num_candidates=10)
    ids = tuple(i for i in candidate_ids if i>=0)
    decision = DownlinkSchedulingDecision(allocation,ids,None)
    return allocation, decision


def portfolio_ppo_loss(current_logp, old_logp, advantage, mask, *, clip=.1):
    """Per genuine augmented-state action; caller owns global world-TTI divisor."""
    if current_logp.shape != old_logp.shape or current_logp.shape != advantage.shape or mask.shape != advantage.shape:
        raise ValueError('PPO shapes mismatch')
    delta = current_logp-old_logp.detach()
    if not bool(torch.isfinite(delta).all()) or bool((delta[mask].abs()>30).any()):
        raise FloatingPointError('Extreme/nonfinite PPO policy drift')
    ratio = torch.exp(delta)
    a = advantage.detach()
    return -(torch.minimum(ratio*a, ratio.clamp(1-clip,1+clip)*a)*mask).sum()


def weighted_loglikelihood(logps, weights):
    """MPO/V-MPO: normalized stopped-gradient positive weights, complete trace logp."""
    if logps.shape != weights.shape or logps.ndim != 1:
        raise ValueError('Expected per-complete-trace [N] arrays')
    if bool((weights < 0).any()) or not bool(torch.isfinite(weights).all()):
        raise ValueError('Invalid importance weights')
    return -(weights.detach()/weights.sum().clamp_min(1e-12) * logps).sum()


def bridge_only_rtrace(trace: PortfolioTrace):
    """Adapt a legal canonical allocation to the existing R-only physical bridge.

    IMPORTANT: All placeholder probability fields are NaN by design: these
    are *NOT* PPO actions and MUST NEVER be used for training/log-likelihood.
    Bridge must consume only allocation and stable candidate mapping.
    """
    from oran_scheduler.rl.phase6_r_actor import RTrace
    actions=trace.allocation.candidate_by_user_slot+1
    invalid=trace.logp.new_full((),float('nan'))
    return RTrace(actions=actions,legal_masks=torch.zeros((8,18,11),dtype=torch.bool,device=actions.device),
                  stage_logp=invalid.expand(8),stage_entropy=invalid.expand(8),logp=invalid,
                  allocation=trace.allocation,decision=trace.decision)
