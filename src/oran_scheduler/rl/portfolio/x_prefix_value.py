"""v1.3 X: causal 21-cell / 40-UE augmented construction-prefix critic.

At each of X's sixteen native goal, bundle, and residual decisions, build an
input that contains ONLY public prephysical history and earlier construction
choices. Future native choices, true H, PHY outcomes, and ACK/deadline events
never enter the value input. Training labels arrive AFTER the full cohort.

This is a bounded training-only V64-like critic; it is not yet the definitive
Phase IV shared-encoder implementation or a resumed full-cohort X campaign.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import math
import torch
from torch import nn
from torch.nn import functional as F
from .w_value_critic import (WCausalValueBatch, WCausalValueFrame,
                             WFullPoolNetworkValue, stack_w_causal_value_frames)
from .physical_trajectory import PortfolioPhysicalTrajectory, PortfolioRecordedDecision
from .x_actor import XFullTrace
from .physical_returns import completed_cohort_targets,physical_boundary_gae

NUM_CELLS=21
NUM_STAGES=16
NUM_COMPONENTS=44
PREFIX_DIM=14


@torch.no_grad()
def x_causal_prefix_features(snap: PortfolioRecordedDecision) -> torch.Tensor:
    """Capture [16,14] at each *start* of a native X construction choice.

    Important: constructing features from a saved complete trace is legitimate
    only because the loop applies actions strictly AFTER capturing the relevant
    stage's input. No final allocation or future action is inspected.
    """
    if not isinstance(snap,PortfolioRecordedDecision) or snap.architecture!='X':
        raise ValueError('X prefix features require a native recorded X action')
    trace=snap.native_trace
    if not isinstance(trace,XFullTrace):
        raise TypeError('X prefix requires exact goal/bundle/residual trace')
    if (trace.goal_actions.shape!=(4,) or trace.bundle_actions.shape!=(4,)
        or trace.actions.shape!=(8,18) or len(trace.proposals)!=4):
        raise ValueError('Incorrect native X construction trace')
    obs=snap.observation
    obs.validate()
    used=torch.zeros(18,10,dtype=torch.bool)
    stopped=torch.zeros(18,dtype=torch.bool)
    targeted=torch.zeros(10,dtype=torch.bool)
    goal_count=0
    bundle_count=0
    last_goal=0
    last_depth=0
    seen_stop=False
    rows=[]
    for s in range(NUM_STAGES):
        is_goal=(s<8 and s%2==0)
        is_bundle=(s<8 and s%2==1)
        is_residual=s>=8
        # Fully occupied bands are deterministically stopped before the first
        # residual choice, not after it. This uses only existing bundles.
        if is_residual:
            stopped |= used.sum(-1)>=8
        # These are all known BEFORE decision s; none comes from PHY truth.
        row=[s/16.,float(is_goal),float(is_bundle),float(is_residual),
             goal_count/4.,bundle_count/4.,float(used.sum())/(18.*8.),
             float(used.any(1).float().mean()),float(targeted.sum())/10.,
             float(stopped.float().mean()),float(seen_stop),
             last_goal/10.,last_depth/4.,float((obs.ue_valid&obs.eligible).sum())/10.]
        rows.append(row)
        if is_goal:
            j=s//2
            g=int(trace.goal_actions[j].item())
            if not 0<=g<=40:
                raise ValueError('X goal outside STOP+40 legal goals')
            if seen_stop and g!=0:
                raise ValueError('X goal after absorbing STOP')
            if g==0:
                seen_stop=True
                last_goal=0;last_depth=0
            else:
                u=(g-1)//4
                last_goal=u+1
                last_depth=(g-1)%4+1
                if targeted[u]:
                    raise ValueError('X duplicate targeted UE')
                targeted[u]=True
                goal_count+=1
        elif is_bundle:
            j=s//2
            b=int(trace.bundle_actions[j].item())
            goal=int(trace.goal_actions[j].item())
            if goal==0:
                if b!=-1:
                    raise ValueError('X bundle after STOP')
            else:
                proposals=trace.proposals[j]
                if not 0<=b<=len(proposals):
                    raise ValueError('Invalid X bundle proposal index')
                if b>0:
                    u=(goal-1)//4
                    for rbg in proposals[b-1]:
                        if not 0<=rbg<18 or used[rbg,u]:
                            raise ValueError('Invalid/duplicated X bundle allocation')
                        used[rbg,u]=True
                    bundle_count+=1
        else:
            j=s-8
            actions=trace.actions[j].detach().cpu().long()
            if bool(((actions<0)|(actions>10)).any()):
                raise ValueError('X residual categorical action out of range')
            stopped |= used.sum(-1)>=8
            for rbg,a in enumerate(actions.tolist()):
                if a==0:
                    stopped[rbg]=True
                else:
                    if stopped[rbg] or used[rbg,a-1]:
                        raise ValueError('X residual violates prior prefix')
                    used[rbg,a-1]=True
            stopped |= used.sum(-1)>=8
    result=torch.tensor(rows,dtype=torch.float32)
    if result.shape!=(16,PREFIX_DIM) or not bool(torch.isfinite(result).all()):
        raise ValueError('X prefix features malformed')
    return result


@dataclass(frozen=True)
class XCausalPrefixBatch:
    public: WCausalValueBatch
    prefix: torch.Tensor    # [T,21,16,14], CPU
    genuine: torch.Tensor   # [T,21,16], CPU

    @property
    def physical_ttis(self):
        return self.public.physical_ttis

    def to(self,device):
        return XCausalPrefixBatch(self.public.to(device),self.prefix.to(device),
                                  self.genuine.to(device))


def make_x_causal_prefix_batch(*,trajectory: PortfolioPhysicalTrajectory,
    frames: Sequence[WCausalValueFrame]) -> XCausalPrefixBatch:
    if not isinstance(trajectory,PortfolioPhysicalTrajectory) or trajectory.architecture!='X':
        raise ValueError('X prefix critic requires native X trajectory')
    public=stack_w_causal_value_frames(frames)
    T=len(trajectory.records)
    if public.physical_ttis!=T:
        raise ValueError('X prefix/public physical TTI mismatch')
    prefix=torch.zeros(T,21,16,PREFIX_DIM,dtype=torch.float32)
    genuine=torch.zeros(T,21,16,dtype=torch.bool)
    for t,record in enumerate(trajectory.records):
        if record.tti_index!=t:
            raise ValueError('Unordered physical X TTI')
        for cid,snap in record.actors.items():
            if not (0<=cid<21 and snap.observation.tti_index==t):
                raise ValueError('X prefix actor/physical clock mismatch')
            prefix[t,cid]=x_causal_prefix_features(snap)
            genuine[t,cid]=snap.genuine.detach().cpu()
    if not bool(genuine.any()):
        raise ValueError('X physical batch has no native stochastic choices')
    return XCausalPrefixBatch(public,prefix,genuine)


class XFullPoolPrefixValue(nn.Module):
    """Predict [T,21,16,44] from causal full-pool and earlier X prefix.

    Global context carries original 40-UE public demand even for excluded UEs.
    Stage-specific head is conditioned on the recorded predecision prefix.
    Both heads initialize to zero, so cold-start advantage is explicitly zero
    but the second cohort can consume real, learned prefix-dependent values.
    """
    def __init__(self,scale:float=1024.):
        super().__init__()
        if not math.isfinite(scale) or scale<=0:
            raise ValueError('Invalid X critic loss scaling')
        self.scale=float(scale)
        self.global_value=WFullPoolNetworkValue(scale=scale)
        self.prefix_net=nn.Sequential(nn.Linear(PREFIX_DIM,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.prefix_head=nn.Linear(64,NUM_COMPONENTS)
        nn.init.zeros_(self.prefix_head.weight)
        nn.init.zeros_(self.prefix_head.bias)

    def forward(self,batch: XCausalPrefixBatch)->torch.Tensor:
        if not isinstance(batch,XCausalPrefixBatch):
            raise TypeError('X needs causal prefix batch')
        T=batch.physical_ttis
        if batch.prefix.shape!=(T,21,16,PREFIX_DIM) or batch.genuine.shape!=(T,21,16):
            raise ValueError('X prefix critic shape mismatch')
        if not bool(torch.isfinite(batch.prefix).all()):
            raise ValueError('Nonfinite X prefix value inputs')
        global_v=self.global_value(batch.public)  # [T,21,44]
        prefix_v=self.prefix_head(self.prefix_net(batch.prefix))/self.scale
        return global_v.unsqueeze(2)+prefix_v


@dataclass(frozen=True)
class XPrefixValueResult:
    loss_before:float
    loss_after:float
    gradient_norm:float
    changed_parameter_tensors:int
    causal_world_ttis:int
    genuine_stage_values:int
    outputs_per_cell:int=44
    cells:int=21
    target_source:str='physical ACK/deadline component-GAE post-cohort'


def train_x_prefix_value_once(*,critic:XFullPoolPrefixValue,
    optimizer:torch.optim.Optimizer,batch:XCausalPrefixBatch,
    component_value_targets:torch.Tensor,max_grad_norm:float=1.) -> XPrefixValueResult:
    if not isinstance(critic,XFullPoolPrefixValue) or not isinstance(batch,XCausalPrefixBatch):
        raise TypeError('Wrong X critic/batch family')
    if component_value_targets.shape!=(batch.physical_ttis,21,44) or not bool(torch.isfinite(component_value_targets).all()):
        raise ValueError('X critic needs full 21-cell real component targets')
    if not math.isfinite(max_grad_norm) or max_grad_norm<=0:
        raise ValueError('Invalid X critic grad clipping')
    device=next(critic.parameters()).device
    batch=batch.to(device)
    target=component_value_targets.detach().to(device,dtype=torch.float32)
    before={k:p.detach().clone() for k,p in critic.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    out=critic(batch)
    # Start-of-TTI supervision covers ALL 21 cells, including inactive cells.
    base=F.mse_loss(out[:,:,0]*critic.scale,target*critic.scale)
    mask=batch.genuine
    if not bool(mask.any()):
        raise ValueError('No genuine native X prefix choices')
    stage=F.mse_loss(out[mask]*critic.scale,
                     target[:,:,None,:].expand_as(out)[mask]*critic.scale)
    loss=base+0.25*stage
    if not bool(torch.isfinite(loss)):
        raise ValueError('Nonfinite X causal value loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(critic.parameters(),max_grad_norm)
    if not bool(torch.isfinite(norm)) or float(norm)<=0:
        raise ValueError('No X physical critic gradient')
    optimizer.step()
    changed=sum(not torch.equal(before[k],p.detach()) for k,p in critic.named_parameters())
    if changed==0:
        raise RuntimeError('X causal critic weights unchanged')
    with torch.no_grad():
        after=critic(batch)
        after_loss=F.mse_loss(after[:,:,0]*critic.scale,target*critic.scale) + .25*F.mse_loss(
            after[mask]*critic.scale,target[:,:,None,:].expand_as(after)[mask]*critic.scale)
    return XPrefixValueResult(float(loss.detach()),float(after_loss.detach()),float(norm.detach()),changed,
         batch.physical_ttis,int(mask.sum().item()))
