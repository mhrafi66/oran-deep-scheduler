"""Phase-IV portfolio *loss and update contracts* (S/W/X/P/T).

This is not a rollout collector or a complete training campaign. Inputs are
recorded causal states/actions, real physical event increments, and frozen
behavior versions. No synthetic packet credit or implicit optimizer steps.

The six architectures may share these numerical contracts, but MUST use
independent simulator instances, optimizers, checkpoints and Slurm jobs.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import math
import torch
from torch import nn
from torch.nn import functional as F


def _finite(x: torch.Tensor, name: str):
    if not isinstance(x, torch.Tensor) or not torch.is_floating_point(x):
        raise TypeError(f"{name} must be floating tensor")
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} contains nonfinite values")


def network_lagrangian(reward:torch.Tensor, costs:torch.Tensor, lambdas:torch.Tensor):
    """C4/C5 per-physical-step reward, mean over ALL controlled cells.

    reward [B,C] and costs [B,C,43] already in common 1e6-bit units.
    lambdas [C,43] is a frozen snapshot; inactive cells are not silently dropped.
    No future ACK or simulated hidden channel may be passed as an event.
    """
    _finite(reward,'reward'); _finite(costs,'costs'); _finite(lambdas,'lambdas')
    if reward.ndim!=2 or costs.shape!=(*reward.shape,43) or lambdas.shape!=(reward.shape[1],43):
        raise ValueError('Expected reward [B,C], costs [B,C,43], duals [C,43]')
    if bool((lambdas<0).any()): raise ValueError('Negative dual multiplier')
    return (reward-(costs*lambdas.detach()[None]).sum(-1)).mean(-1)


def projected_fresh_cohort_duals(duals:torch.Tensor,cohort_costs:torch.Tensor,*,
                                 step_size:float=.01,upper:float=20.):
    """C6: updates only from FOUR complete FRESH cohort mean costs [4,C,43].

    Caller proves independence and final closure. Returned tensor has no graph
    link to actor or critic and does not mutate the frozen input snapshot.
    """
    _finite(duals,'duals'); _finite(cohort_costs,'cohort_costs')
    if cohort_costs.ndim!=3 or cohort_costs.shape[0]!=4 or cohort_costs.shape[1:]!=duals.shape or duals.ndim!=2 or duals.shape[1]!=43:
        raise ValueError('Need four fresh closed-cohort [C,43] measurements')
    if step_size<=0 or upper<=0 or bool((duals<0).any()): raise ValueError('Invalid dual specification')
    return (duals.detach()+step_size*cohort_costs.detach().mean(0)).clamp(0.,upper)


def s_twin_bellman_target(reward:torch.Tensor,costs:torch.Tensor,duals:torch.Tensor,
                          target_next_twin_q:torch.Tensor,terminal:torch.Tensor):
    """S4: reward + E_{4 fresh next actions} min(Q_target1,Q_target2), gamma=1.

    q [B,4,2] is from target networks on independently sampled COMPLETE
    next-world allocations. Must NOT use the same Q for target and live update.
    """
    _finite(target_next_twin_q,'target next Q')
    scalar=network_lagrangian(reward,costs,duals)
    if target_next_twin_q.shape!=(scalar.numel(),4,2) or terminal.shape!=scalar.shape or terminal.dtype!=torch.bool:
        raise ValueError('S requires four twin-Q next-action samples per world transition')
    with torch.no_grad():
        next_v=target_next_twin_q.detach().amin(-1).mean(-1)
        return scalar.detach()+(~terminal).to(scalar.dtype)*next_v


def s_twin_q_loss(live_q1:torch.Tensor,live_q2:torch.Tensor,targets:torch.Tensor):
    _finite(live_q1,'Q1'); _finite(live_q2,'Q2'); _finite(targets,'Bellman targets')
    if live_q1.ndim!=1 or live_q1.shape!=live_q2.shape or live_q1.shape!=targets.shape:
        raise ValueError('S twins expect same [B] scalar Q and targets')
    y=targets.detach()
    return 0.5*((live_q1-y).square().mean()+(live_q2-y).square().mean())


@torch.no_grad()
def s_polyak_update(target:nn.Module,live:nn.Module,rate:float=.005):
    if not 0<rate<=1:raise ValueError('Polyak rate out of range')
    a=target.state_dict();b=live.state_dict()
    if a.keys()!=b.keys():raise ValueError('S twin state keys disagree')
    for k in a:
        if a[k].shape!=b[k].shape:raise ValueError(f'Parameter shape mismatch: {k}')
        if torch.is_floating_point(a[k]):
            a[k].lerp_(b[k],rate)
        else:
            a[k].copy_(b[k])
    target.load_state_dict(a,strict=True)


def s_mpo_objectives(candidate_q_twins:torch.Tensor,replayed_logps:torch.Tensor,
                     eta:torch.Tensor,measured_reference_kl:torch.Tensor,
                     alpha:torch.Tensor,*,e_budget:float=.1,kl_budget:float=.02):
    """S2/S3: E-step over complete samples; actor projects trace probabilities.

    q [B,N,2], replayed logps [B,N], independent reference KL [B].
    Important: reference KL MUST come from separate frozen pi0 sampled prefixes,
    never the Q-weighted E-step traces. alpha/eta are positive dual variables.
    Returns (actor_loss, eta_loss, policy_KL, frozen_E_weights).
    """
    _finite(candidate_q_twins,'S samples');_finite(replayed_logps,'S logp')
    _finite(eta,'eta');_finite(alpha,'alpha');_finite(measured_reference_kl,'S KL')
    if candidate_q_twins.ndim!=3 or candidate_q_twins.shape[-1]!=2 or candidate_q_twins.shape[1]<2:
        raise ValueError('S requires [B,N>=2,2] twin Q samples')
    b,n,_=candidate_q_twins.shape
    if replayed_logps.shape!=(b,n) or measured_reference_kl.shape!=(b,):
        raise ValueError('MPO trace/Q/KL batch mismatch')
    if eta.numel()!=1 or alpha.numel()!=1 or bool(eta.detach()<=0) or bool(alpha.detach()<0):
        raise ValueError('MPO requires eta>0 and alpha>=0')
    if not (math.isfinite(e_budget) and math.isfinite(kl_budget) and e_budget>0 and kl_budget>0):raise ValueError('Positive MPO budgets required')
    q=candidate_q_twins.detach().amin(-1)
    weights=torch.softmax(q/eta.detach(),dim=-1).detach()
    logmeanexp=torch.logsumexp(q/eta,dim=1)-math.log(n)
    eta_loss=eta*(e_budget+logmeanexp.mean())
    kl=measured_reference_kl.mean()
    actor_loss=-(weights*replayed_logps).sum(-1).mean()+alpha.detach()*kl
    return actor_loss,eta_loss,kl,weights


def exact_masked_categorical_kl(reference_logits:torch.Tensor,new_logits:torch.Tensor,
                                 legal:torch.Tensor):
    """Chain-rule KL atom at SAME visited legal prefix, D_KL(pi0 || pi)."""
    _finite(reference_logits,'reference logits');_finite(new_logits,'new logits')
    if reference_logits.shape!=new_logits.shape or reference_logits.shape!=legal.shape or legal.dtype!=torch.bool or not bool(legal.any(-1).all()):
        raise ValueError('Categorical KL mask or shape mismatch')
    old=reference_logits.detach().masked_fill(~legal,torch.finfo(reference_logits.dtype).min)
    new=new_logits.masked_fill(~legal,torch.finfo(new_logits.dtype).min)
    old_lp=F.log_softmax(old,dim=-1).masked_fill(~legal,0.)
    new_lp=F.log_softmax(new,dim=-1).masked_fill(~legal,0.)
    p=F.softmax(old,dim=-1).masked_fill(~legal,0.)
    return (p*(old_lp-new_lp)).sum(-1)


def w_vmpo_objectives(full_trace_logps:torch.Tensor,
                      frozen_scalar_advantages:torch.Tensor,eta:torch.Tensor,
                      reference_kl:torch.Tensor,alpha:torch.Tensor,*,
                      top_fraction:float=.5,epsilon_e:float=.1):
    """W3/W4: full-world trace V-MPO on top-half advantage samples.

    KL must come from the UNWEIGHTED reference-prefix distribution. Scalar
    advantage belongs to whole network physical allocations, not RBG rewards.
    """
    _finite(full_trace_logps,'W trace logp');_finite(frozen_scalar_advantages,'W A')
    _finite(eta,'W eta');_finite(alpha,'W alpha');_finite(reference_kl,'W ref KL')
    if full_trace_logps.ndim!=1 or len(full_trace_logps)<2 or frozen_scalar_advantages.shape!=full_trace_logps.shape:
        raise ValueError('W requires >=2 matched full-world trace advantages')
    if reference_kl.ndim!=1 or reference_kl.shape!=full_trace_logps.shape:
        raise ValueError('W reference KL must have one record per full-world sample')
    if eta.numel()!=1 or alpha.numel()!=1 or bool(eta.detach()<=0) or bool(alpha.detach()<0) or not 0<top_fraction<=1:
        raise ValueError('Invalid W dual or elite fraction')
    n=max(1,math.ceil(full_trace_logps.numel()*top_fraction))
    raw=frozen_scalar_advantages.detach()
    # W.8 specifies one batch scale, independent of a cell/RBG partition.
    # A constant return batch has no learnable ranking: fail closed, skip.
    centered=raw-raw.mean()
    sigma=centered.square().mean().sqrt()
    if bool(sigma<=1e-8):
        raise ValueError('W has no return contrast: skip V-MPO actor step')
    a=centered/sigma
    top=torch.topk(a,n,sorted=True).indices
    elite=a[top]
    weights=torch.softmax(elite/eta.detach(),0).detach()
    actor_loss=-(weights*full_trace_logps[top]).sum()+alpha.detach()*reference_kl.mean()
    eta_loss=eta*(epsilon_e+torch.logsumexp(elite/eta,dim=0)-math.log(n))
    return actor_loss,eta_loss,reference_kl.mean(),top,weights


def x_component_ppo_loss(new_components:torch.Tensor,old_components:torch.Tensor,
                         scalar_advantages:torch.Tensor,genuine:torch.Tensor,*,
                         clip:float=.1,physical_ttis:int,entropy:torch.Tensor|None=None,
                         entropy_coeff:float=.001):
    """X: separate genuine prefix ratios for 4 goal, 4 bundle, 8 residual.

    Inputs [T,C,16] retain exact X component ordering; no rewarding proposals
    or partial original bytes. The shared scalar advantage is [T,C,16] at the
    precomponent state. Divide by physical TTIs, not number of active heads.
    """
    _finite(new_components,'X new logp');_finite(old_components,'X old logp')
    _finite(scalar_advantages,'X A')
    if new_components.ndim!=3 or new_components.shape[-1]!=16 or new_components.shape!=old_components.shape or new_components.shape!=scalar_advantages.shape or genuine.shape!=new_components.shape or genuine.dtype!=torch.bool:
        raise ValueError('X requires aligned [T,C,16] logp, A, and genuine flags')
    if not 0<clip<1 or physical_ttis<1 or physical_ttis!=new_components.shape[0]:
        raise ValueError('Invalid X physical-time divisor or clip')
    diff=new_components-old_components.detach()
    if bool((diff[genuine].abs()>30).any()):
        raise FloatingPointError('Extreme PPO policy drift; reject update, do not clamp log ratios')
    ratio=diff.exp(); a=scalar_advantages.detach()
    surrogate=torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a)
    loss=-(surrogate*genuine).sum()/physical_ttis
    if entropy is not None:
        _finite(entropy,'X prefix entropy')
        if entropy.shape!=genuine.shape:raise ValueError('X entropy shape')
        loss=loss-entropy_coeff*(entropy*genuine).sum()/physical_ttis
    return loss


def t_hierarchical_ppo_loss(selector_new_logp:torch.Tensor,selector_old_logp:torch.Tensor,
                            selector_advantage:torch.Tensor,
                            allocator_new_logps:torch.Tensor,allocator_old_logps:torch.Tensor,
                            allocator_advantages:torch.Tensor,allocator_genuine:torch.Tensor,*,
                            physical_ttis:int,clip:float=.1,
                            selector_entropy:torch.Tensor|None=None,
                            allocator_entropies:torch.Tensor|None=None,
                            entropy_coeff:float=.001):
    """T: exactly ONE selector ratio and 8 genuine R stages per cell-TTI.

    Selector logp MUST be T1 (sum selected logits minus log Z), not an
    ordered top-k proxy. Both losses share one /physical_ttis normalization.
    """
    _finite(selector_new_logp,'T selector logp');_finite(selector_old_logp,'T old subset logp')
    _finite(selector_advantage,'T selector A');_finite(allocator_new_logps,'T allocator logp')
    _finite(allocator_old_logps,'T old allocator logp');_finite(allocator_advantages,'T allocator A')
    if selector_new_logp.ndim!=2 or selector_old_logp.shape!=selector_new_logp.shape or selector_advantage.shape!=selector_new_logp.shape:
        raise ValueError('T selector must be [T,C]')
    if allocator_new_logps.shape!=(*selector_new_logp.shape,8) or allocator_old_logps.shape!=allocator_new_logps.shape or allocator_advantages.shape!=allocator_new_logps.shape or allocator_genuine.shape!=allocator_new_logps.shape or allocator_genuine.dtype!=torch.bool:
        raise ValueError('T downstream requires [T,C,8]')
    if physical_ttis!=selector_new_logp.shape[0] or physical_ttis<=0 or not 0<clip<1:
        raise ValueError('Invalid physical divisor or clip')
    def surrogate(current,previous,a):
        delta=current-previous.detach()
        if bool((delta.abs()>30).any()):
            raise FloatingPointError('Extreme hierarchical PPO policy drift')
        r=delta.exp()
        return torch.minimum(r*a.detach(),r.clamp(1-clip,1+clip)*a.detach())
    # All cells make a subset decision, even when k=0 or 10 is deterministic:
    # its exact logp is then zero, so the score-gradient is zero.
    selected=surrogate(selector_new_logp,selector_old_logp,selector_advantage).sum()
    allocation=(surrogate(allocator_new_logps,allocator_old_logps,allocator_advantages)*allocator_genuine).sum()
    loss=-(selected+allocation)/physical_ttis
    if selector_entropy is not None:
        _finite(selector_entropy,'T selector entropy')
        if selector_entropy.shape!=selector_new_logp.shape:raise ValueError('T selector entropy shape')
        loss-=entropy_coeff*selector_entropy.sum()/physical_ttis
    if allocator_entropies is not None:
        _finite(allocator_entropies,'T allocator entropy')
        if allocator_entropies.shape!=allocator_new_logps.shape:raise ValueError('T allocator entropy shape')
        loss-=entropy_coeff*(allocator_entropies*allocator_genuine).sum()/physical_ttis
    return loss


def p_expert_iteration_batch_loss(student_joint_trace_logps:torch.Tensor,
                                  independent_validation_returns:torch.Tensor,*,
                                  temperature:float=.1):
    """P2: per-state independently validated candidate weights, whole traces.

    Inputs [B,N] with B public root states and N complete student-compatible
    candidate action traces. Caller enforces CausalBelief and disjoint seeds.
    """
    _finite(student_joint_trace_logps,'P student trace logp')
    _finite(independent_validation_returns,'P independent returns')
    if student_joint_trace_logps.ndim!=2 or independent_validation_returns.ndim!=3 or independent_validation_returns.shape[:2]!=student_joint_trace_logps.shape or independent_validation_returns.shape[2]<2:
        raise ValueError('P needs independent validation [B,candidate,scenarios]')
    if temperature<=0:raise ValueError('P temperature must be positive')
    weights=torch.softmax(independent_validation_returns.detach().mean(-1)/temperature,-1)
    return -(weights*student_joint_trace_logps).sum(-1).mean(),weights.detach()


def p_observation_only_value_loss(current_values:torch.Tensor,physical_gae_targets:torch.Tensor):
    """P: train actual on-policy physical observation values, NOT teacher scores."""
    _finite(current_values,'P values');_finite(physical_gae_targets,'P targets')
    if current_values.ndim!=3 or current_values.shape[-1]!=44 or current_values.shape!=physical_gae_targets.shape:
        raise ValueError('P critic expects [T,C,44] physical component values')
    return F.mse_loss(current_values,physical_gae_targets.detach())
