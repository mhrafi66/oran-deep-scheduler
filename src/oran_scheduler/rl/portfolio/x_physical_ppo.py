"""X native sixteen-component PPO driven by REAL closed-cohort physical returns.

BOUNDED ACTOR-ONLY ACCEPTANCE: uses zero 44-component values explicitly for
physical GAE. This is NOT the final X design's augmented-prefix 21-cell
44-component V64 critic. Each genuine goal, bundle, and residual action uses
its exact causal teacher-forced likelihood and the world physical-time reward
assigned to its TTI. No reward is credited for predicted packet completion.
"""
from __future__ import annotations
from dataclasses import dataclass
import copy, math
import torch
from .x_actor import XCompletionBundleActor
from .learning_core import x_component_ppo_loss
from .physical_returns import completed_cohort_targets,physical_boundary_gae
from .physical_trajectory import PortfolioPhysicalTrajectory


@dataclass(frozen=True)
class XPhysicalPPOBatch:
    trajectory: PortfolioPhysicalTrajectory
    old_components: torch.Tensor   # [T,21,16], CPU
    genuine: torch.Tensor          # [T,21,16], CPU
    advantages: torch.Tensor       # [T,21,16], CPU: scalar world GAE repeated
    physical_ttis: int
    timely_reward: float
    baseline: str = 'zero-prefix-value-diagnostic-only'


def make_x_physical_ppo_batch(trajectory: PortfolioPhysicalTrajectory,
                              frozen_duals: torch.Tensor, *,
                              frozen_prefix_values: torch.Tensor | None = None,
                              trace_lambda: float = .95) -> XPhysicalPPOBatch:
    if not isinstance(trajectory,PortfolioPhysicalTrajectory) or trajectory.architecture!='X':
        raise ValueError('Only native X physical trajectory accepted')
    targets=completed_cohort_targets(trajectory,frozen_duals)
    T=len(trajectory.records)
    if frozen_prefix_values is None:
        # Retained solely for the v1.2 explicit zero-baseline acceptance.
        prefix_values=torch.zeros(T,21,16,44,dtype=torch.float64)
        baseline='zero-prefix-value-diagnostic-only'
    else:
        if (frozen_prefix_values.shape!=(T,21,16,44)
            or not bool(torch.isfinite(frozen_prefix_values).all())):
            raise ValueError('X critic must supply frozen [T,21,16,44] causal prefix values')
        prefix_values=frozen_prefix_values.detach().cpu().double().clone()
        baseline='frozen-causal-16-stage-44-component-prefix-values'
    # Only the 0th, pre-construction stage advances across PHYSICAL TTIs.
    # Within-TTI prefix decisions are zero-time and receive no fictitious reward.
    start_values=prefix_values[:,:,0,:]
    values=torch.cat((start_values,torch.zeros(1,21,44,dtype=torch.float64)),dim=0)
    gae=physical_boundary_gae(targets,values,trace_lambda=trace_lambda)
    old=torch.zeros(T,21,16,dtype=torch.float64)
    genuine=torch.zeros(T,21,16,dtype=torch.bool)
    for record in trajectory.records:
        for cid,snap in record.actors.items():
            if snap.architecture!='X' or snap.x_aux is None:
                raise ValueError('X must record published auxiliary inputs')
            if snap.old_components.shape!=(16,) or snap.genuine.shape!=(16,):
                raise ValueError('X native component dimension mismatch')
            old[record.tti_index,cid]=snap.old_components.detach().double()
            genuine[record.tti_index,cid]=snap.genuine.detach().bool()
    if not bool(genuine.any()):
        raise ValueError('No genuine X policy choices in physical cohort')
    # The shared 21-cell Lagrangian advantage belongs to this WHOLE WORLD TTI.
    # Within-TTI construction has no artificial gamma discount or reward.
    # Each prefix in one cell observes the SAME realized physical outcome,
    # but has a different conditional baseline after earlier X choices.
    # Replace that cell's start baseline in the 21-cell mean Lagrangian.
    # All 43 original-demand dual prices remain present, including excluded UEs.
    start_scalar=start_values[:,:,0] - (start_values[:,:,1:]*targets.duals[None]).sum(-1)
    prefix_scalar=prefix_values[:,:,:,0] - (prefix_values[:,:,:,1:]*targets.duals[None,:,None]).sum(-1)
    baseline_correction=(start_scalar[:,:,None]-prefix_scalar)/21.
    advantages=gae.world_advantages[:,None,None]+baseline_correction
    if not bool(torch.isfinite(advantages).all()):
        raise ValueError('Nonfinite physical X advantages')
    return XPhysicalPPOBatch(trajectory,old,genuine,advantages,T,
                              float(targets.feedback[:,:,0].sum()),baseline)


def x_replay_component_tensor(actor:XCompletionBundleActor,
                              batch:XPhysicalPPOBatch,
                              *,check_reference=False)->torch.Tensor:
    if not isinstance(actor,XCompletionBundleActor):
        raise TypeError('Need X completion-bundle actor')
    device=next(actor.parameters()).device
    rows=[]
    for record in batch.trajectory.records:
        cells=[]
        for cid in range(21):
            if cid not in record.actors:
                cells.append(torch.zeros(16,device=device))
                continue
            snap=record.actors[cid]
            if snap.architecture!='X':
                raise ValueError('Non-X snapshot in X physical batch')
            live=snap.replay(actor)
            if live.component_logps.shape!=(16,) or not torch.equal(
                    live.genuine_components.cpu(),snap.genuine.cpu()):
                raise ValueError('X genuine component replay mismatch')
            if check_reference and not bool(torch.allclose(
                    live.component_logps.detach().cpu().double(),
                    snap.old_components.double(),atol=2e-4,rtol=2e-5)):
                raise ValueError('X generating policy does not reproduce old 16-component likelihood')
            cells.append(live.component_logps)
        rows.append(torch.stack(cells))
    return torch.stack(rows)


@dataclass(frozen=True)
class XPhysicalPPOStep:
    accepted: bool
    loss: float
    gradient_norm: float
    changed_parameter_tensors: int
    genuine_components: int
    active_world_ttis: int
    max_selected_component_log_ratio: float
    physical_ttis: int
    baseline: str
    source: str = 'real-original-packet-ACK/deadline-GAE'


def x_physical_ppo_actor_step(*,actor:XCompletionBundleActor,
    reference:XCompletionBundleActor,optimizer:torch.optim.Optimizer,
    batch:XPhysicalPPOBatch,clip:float=.1,lr_guard_max_log_ratio:float=.2,
    max_grad_norm:float=1.) -> XPhysicalPPOStep:
    if not isinstance(batch,XPhysicalPPOBatch):
        raise TypeError('Expected X native physical batch')
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError('X reference must be frozen generating actor')
    if next(actor.parameters()).device!=next(reference.parameters()).device:
        raise ValueError('X reference/actor device mismatch')
    if not 0<clip<1 or not 0<lr_guard_max_log_ratio<2 or not max_grad_norm>0:
        raise ValueError('Invalid bounded PPO stability parameters')
    device=next(actor.parameters()).device
    old=batch.old_components.to(device,dtype=torch.float32)
    genuine=batch.genuine.to(device)
    advantages=batch.advantages.to(device,dtype=torch.float32)
    if int(genuine.sum())<2 or float(advantages[genuine].std())<1e-9:
        raise ValueError('No genuine physical X return contrast')
    # REFUSE updates if this reference did not generate the recorded trace.
    with torch.no_grad():
        x_replay_component_tensor(reference,batch,check_reference=True)
    optimizer.zero_grad(set_to_none=True)
    current=x_replay_component_tensor(actor,batch)
    if float((current.detach()[genuine]-old[genuine]).abs().max()) > lr_guard_max_log_ratio:
        raise ValueError("X policy already exceeds frozen-reference trust guard")
    before={k:v.detach().clone() for k,v in actor.state_dict().items()}
    opt_before=copy.deepcopy(optimizer.state_dict())
    loss=x_component_ppo_loss(current,old,advantages,genuine,
                              clip=clip,physical_ttis=batch.physical_ttis)
    if not bool(torch.isfinite(loss)):
        raise ValueError('Nonfinite physical-return X PPO objective')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(actor.parameters(),max_grad_norm)
    if not bool(torch.isfinite(grad)) or float(grad)<=0:
        raise ValueError('X PPO produced no finite physical actor gradient')
    optimizer.step()
    changed=sum(not torch.equal(before[k],v.detach()) for k,v in actor.state_dict().items())
    if changed<1:
        raise RuntimeError('X actor weights did not change')
    with torch.no_grad():
        after=x_replay_component_tensor(actor,batch)
        ratio=float((after[genuine]-old[genuine]).abs().max())
    accepted=math.isfinite(ratio) and ratio<=lr_guard_max_log_ratio
    if not accepted:
        actor.load_state_dict(before)
        optimizer.load_state_dict(opt_before)
        changed=0
    return XPhysicalPPOStep(accepted,float(loss.detach()),float(grad.detach()),
        changed,int(genuine.sum()),int(genuine.any((-1,-2)).sum()),ratio,
        batch.physical_ttis,batch.baseline)
