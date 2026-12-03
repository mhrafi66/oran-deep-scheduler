"""X completion-bundle construction: four causal goal/bundle rounds + R residual stages.

This is an *actor and physical-action* implementation, not a completed X
physical-time PPO/critic learner. Raw public prefix bytes and nominal reported
payload MUST be supplied explicitly; normalized features aren't invertible.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from oran_scheduler.rl.phase6_r_actor import RDecoderD64, RRelationalActor
from .common import PortfolioTrace, incidence_to_allocation, masked_choice
from .x_bundles import XGoalBundleHead


@dataclass(frozen=True)
class XPublicAux:
    raw_prefix_bytes: torch.Tensor       # [10,4], exact eligible public EDF bytes
    nominal_bytes: torch.Tensor          # [10,18], causal estimated solo bytes
    source: str                          # explicit public provenance

    def validate(self, obs):
        if not self.source.startswith('published:'):
            raise ValueError('X auxiliary inputs require published causal provenance')
        for name, shape in (('raw_prefix_bytes',(10,4)),('nominal_bytes',(10,18))):
            tensor=getattr(self,name)
            if not isinstance(tensor,torch.Tensor) or tensor.shape!=shape or tensor.device!=obs.ue.device or not torch.is_floating_point(tensor):
                raise ValueError(f'X {name} has invalid shape, device or dtype')
            if not bool(torch.isfinite(tensor).all()) or bool((tensor<0).any()):
                raise ValueError(f'X {name} has nonfinite or negative public bytes')
        # A padded or ineligible UE may not acquire positive demand.
        if bool((self.raw_prefix_bytes[~(obs.ue_valid&obs.eligible)]>0).any()):
            raise ValueError('X raw prefix bytes include a noneligible user')


def x_public_aux_from_state(*,state,obs,reported_rates,rate_source:str,
                             data_re_per_rbg:float=156.) -> XPublicAux:
    """Construct X causal goals from public EDF packets and reported solo rates.

    `reported_rates` is full LOCAL UE [40,18] in *bits/RE*, not a true-H
    post-schedule SINR, ACK result or normalized actor feature. A nominal
    transport payload proxy is rate * data RE / 8, not guaranteed capacity.
    Caller owns calibration and must document rate source/RE geometry.
    """
    from oran_scheduler.simulator.phase4_training_world import Phase4WorldState
    if not isinstance(state,Phase4WorldState) or not rate_source.startswith('published:'):
        raise ValueError('X prefix builder requires public state and published rate provenance')
    if state.tti_index!=obs.tti_index or state.tensors.radio_source_id!=obs.radio_source_id:
        raise ValueError('X prefix builder received mismatched public observation')
    if not isinstance(reported_rates,torch.Tensor) or reported_rates.shape!=(40,18) or reported_rates.device!=obs.ue.device:
        raise ValueError('X reported rate tensor must be [40,18] on policy device')
    if not bool(torch.isfinite(reported_rates).all()) or bool((reported_rates<0).any()):
        raise ValueError('X reported solo rate must be finite and nonnegative')
    re = torch.as_tensor(data_re_per_rbg,device=obs.ue.device,dtype=obs.ue.dtype)
    if re.shape not in ((),(18,)) or not bool(((re>0)&(re<=16*12*14)).all()):
        raise ValueError('X nominal data RE geometry invalid')
    if state.packets is None:
        raise ValueError("X raw packet builder requires an actual public packet snapshot")
    by_ue={u:[] for u in range(40)}
    for flow in state.packets.flows:
        by_ue[flow.ue_index].extend(flow.packets)
    raw=torch.zeros((10,4),device=obs.ue.device,dtype=obs.ue.dtype)
    estimates=torch.zeros((10,18),device=obs.ue.device,dtype=obs.ue.dtype)
    for pos,u in enumerate(obs.candidate_ids):
        if u<0: continue
        packets=sorted(by_ue[u],key=lambda p:(float('inf') if p.deadline_tti is None else p.deadline_tti,p.arrival_tti,p.packet_id))
        total=0.
        for depth,packet in enumerate(packets[:4]):
            total+=float(packet.eligible_unsent_bytes)
            # Waiting-retry users have no legal new-data action this TTI.
            raw[pos,depth]=total if bool(obs.eligible[pos]) else 0.
        estimates[pos]=reported_rates[u]*re/8.
    result=XPublicAux(raw,estimates,rate_source)
    result.validate(obs)
    # By construction, the public EDF snapshot and the same normalized tensor
    # builder must agree about the first four real packets.
    if any(int(obs.packet_valid[p].sum().item()) != min(4,len(by_ue[u]))
           for p,u in enumerate(obs.candidate_ids) if u>=0):
        raise ValueError('X raw packet EDF order diverged from causal tensor window')
    return result


@dataclass(frozen=True)
class XFullTrace(PortfolioTrace):
    goal_actions: torch.Tensor           # [4], STOP=0, 1..40 goal
    bundle_actions: torch.Tensor         # [4], -1 for no bundle, 0 for SKIP
    goal_masks: torch.Tensor             # [4,41], including forced zero-padding
    proposals: tuple[tuple[tuple[int,...],...],...]
    genuine_components: torch.Tensor     # [16], 4 goal + 4 bundle + 8 residual
    component_entropies: torch.Tensor


class XCompletionBundleActor(nn.Module):
    """A causal complete 18-band allocation with exact *native* trace probability.

    Goal and bundle can be replayed exactly on the SAME observation + public
    auxiliary input. The underlying physical transmission is performed later
    by the common HARQ/CSI bridge; goals never earn fabricated completion.
    """
    def __init__(self):
        super().__init__()
        self.head=XGoalBundleHead()
        self.residual_decoder=RDecoderD64()

    def rollout(self,obs,aux:XPublicAux,*,goal_actions=None,bundle_actions=None,
                residual_actions=None,greedy=False,generator=None):
        obs.validate(); aux.validate(obs)
        device=obs.ue.device
        if goal_actions is not None and (goal_actions.shape!=(4,) or goal_actions.device!=device or goal_actions.dtype not in (torch.int32,torch.int64)):
            raise ValueError('X goal replay requires four integer choices on observation device')
        if bundle_actions is not None and (bundle_actions.shape!=(4,) or bundle_actions.device!=device or bundle_actions.dtype not in (torch.int32,torch.int64)):
            raise ValueError('X bundle replay requires four integer choices on observation device')
        if residual_actions is not None and (residual_actions.shape!=(8,18) or residual_actions.device!=device or residual_actions.dtype not in (torch.int32,torch.int64)):
            raise ValueError('X residual replay requires [8,18] integer choices')
        cache=self.head.encoder(obs)
        used=torch.zeros((18,10),dtype=torch.bool,device=device)
        targeted=torch.zeros(10,dtype=torch.bool,device=device)
        goals=[]; bundles=[]; proposals=[]; g_masks=[]
        component_logps=[]; component_entropies=[]; component_genuine=[]
        finished=False
        for j in range(4):
            if finished:
                if goal_actions is not None and int(goal_actions[j])!=0:
                    raise ValueError('Nonabsorbing X goal STOP padding')
                if bundle_actions is not None and int(bundle_actions[j])!=-1:
                    raise ValueError('X bundle after goal STOP padding')
                goals.append(torch.tensor(0,dtype=torch.long,device=device))
                bundles.append(torch.tensor(-1,dtype=torch.long,device=device))
                proposals.append(())
                g_masks.append(torch.cat((torch.ones(1,dtype=torch.bool,device=device),torch.zeros(40,dtype=torch.bool,device=device))))
                zero=obs.ue.new_zeros(())
                component_logps.extend((zero,zero));component_entropies.extend((zero,zero))
                component_genuine.extend((False,False))
                continue
            valid=self.head.goal_masks(obs,targeted,aux.raw_prefix_bytes)
            # Exclude goals without a PHY-legal, capacity-respecting RBG.
            remaining=(used.sum(-1)<8)
            stream=(used*obs.ranks[None,:]).sum(-1)
            room=(stream[:,None]+obs.ranks[None,:])<=16
            legal_band=(obs.rbg[:,2]>.5)[:,None]&(~used)&remaining[:,None]&room
            valid=valid&legal_band.any(0)[:,None]
            if goal_actions is not None:
                goal=goal_actions[j]
            else:
                goal=None
            if bundle_actions is not None:
                bundle_choice=None if int(bundle_actions[j])<0 else bundle_actions[j]
            else:
                bundle_choice=None
            # Passing the capacity-aware legal mask ensures invalid goals are not
            # sampled, even if a raw-public byte prefix is present.
            choice=self.head.single_round(obs,targeted=targeted,used=used,
                raw_prefix_bytes=aux.raw_prefix_bytes,nominal_bytes=aux.nominal_bytes,
                goal=goal,bundle=bundle_choice,greedy=greedy,generator=generator,
                cache=cache,goal_legal_override=valid)
            goalmask=torch.cat((torch.ones(1,dtype=torch.bool,device=device),valid.flatten()))
            goals.append(choice.goal);g_masks.append(goalmask)
            if int(choice.goal)==0:
                if bundle_actions is not None and int(bundle_actions[j])!=-1:
                    raise ValueError('X goal STOP cannot have a bundle action')
                finished=True
                bundles.append(torch.tensor(-1,dtype=torch.long,device=device))
                proposals.append(())
                component_logps.extend((choice.logp,obs.ue.new_zeros(())))
                component_entropies.extend((choice.entropy,obs.ue.new_zeros(())))
                component_genuine.extend((bool(valid.any()),False))
                continue
            u=(int(choice.goal)-1)//4
            # Only the chosen user's physically admissible bands may enter a bundle.
            incidence=choice.bundle_incidence
            if bool((incidence & ~legal_band[:,u]).any()):
                raise ValueError('X bundle violates stream/user/radio legality')
            used=used|torch.zeros_like(used).scatter(1,torch.full((18,1),u,device=device,dtype=torch.long),incidence[:,None])
            targeted=targeted|torch.nn.functional.one_hot(torch.tensor(u,device=device),num_classes=10).bool()
            bundles.append(choice.bundle); proposals.append(choice.proposals)
            # Head reports summed goal+bundle logp; retrieve factors exactly via
            # the same legal categorical law rather than treating joint as one PPO choice.
            # The split is populated by head.single_round in v0.3.
            component_logps.extend((choice.goal_logp,choice.bundle_logp))
            component_entropies.extend((choice.goal_entropy,choice.bundle_entropy))
            component_genuine.extend((True,len(choice.proposals)>0))
        stopped=used.sum(-1)>=8
        residual=[]; residual_masks=[]
        for j in range(8):
            legal=RRelationalActor._legal(obs,used,stopped)
            logits=self.residual_decoder(obs,cache,used,j)
            selected,lp,entropy=masked_choice(logits,legal,
                None if residual_actions is None else residual_actions[j],
                greedy=greedy,generator=generator)
            forced=stopped | (obs.rbg[:,2]<=.5) | (used.sum(-1)>=8)
            if bool((forced&(selected!=0)).any()):
                raise ValueError('X residual action after STOP/closed band')
            genuine=(~forced)&(legal[:,1:].any(-1))
            residual.append(selected); residual_masks.append(legal)
            # Model's per-stage categorical likelihood includes forced STOP p=1.
            component_logps.append(lp.sum())
            component_entropies.append(entropy.sum())
            component_genuine.append(bool(genuine.any()))
            chosen=selected>0
            fill=torch.zeros_like(used).scatter(1,(selected-1).clamp_min(0)[:,None],chosen[:,None])
            used=used|fill
            stopped=stopped|(selected==0)|(used.sum(-1)>=8)
        allocation,decision=incidence_to_allocation(used,obs.candidate_ids)
        components=torch.stack(component_logps)
        all_entropy=torch.stack(component_entropies)
        return XFullTrace(logp=components.sum(),entropy=all_entropy.sum(),
            allocation=allocation,decision=decision,actions=torch.stack(residual),
            legal_masks=torch.stack(residual_masks),component_logps=components,
            goal_actions=torch.stack(goals),bundle_actions=torch.stack(bundles),
            goal_masks=torch.stack(g_masks),proposals=tuple(proposals),
            genuine_components=torch.tensor(component_genuine,dtype=torch.bool,device=device),
            component_entropies=all_entropy)

    forward=rollout
