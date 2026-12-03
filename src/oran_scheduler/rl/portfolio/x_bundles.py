"""X: bounded deterministic causal bundle proposals and conditional goal law.

Proposal generation uses published nominal rates/ages/error/overlap only.
This module does NOT grant packet completion rewards for proposed capacity.
A complete X actor still requires the goal+bundle+residual prefix critic/GAE.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from oran_scheduler.rl.phase6_r_actor import REncoderE64
from .common import masked_choice


def propose_bundles(*,nominal:torch.Tensor,age:torch.Tensor,error:torch.Tensor,
                    overlap:torch.Tensor,legal:torch.Tensor,demand:float):
    """At most 24 unique prefixes across three deterministic rankings.

    Zero-length bundle is NOT a proposal; SKIP is the actor's separate choice.
    The nominal input must be a nonnegative causal byte estimate [18].
    """
    tensors=(nominal,age,error,overlap,legal)
    if any(t.shape!=(18,) for t in tensors) or legal.dtype!=torch.bool:
        raise ValueError('Bundle inputs must be 18-wide')
    if not all(bool(torch.isfinite(t).all()) for t in tensors[:4]) or bool((nominal<0).any()) or demand<0:
        raise ValueError('Invalid nominal PHY data')
    scores=(nominal, nominal/(1+age/8+error),nominal/(1+2*overlap))
    results=[]
    for value in scores:
        order=sorted((i for i in range(18) if bool(legal[i])),
                     key=lambda i:(-float(value[i]),i))
        if not order: continue
        cumulative=0.; needed=len(order)
        for ix,i in enumerate(order):
            cumulative+=float(nominal[i])
            if cumulative>=demand:
                needed=ix+1
                break
        sizes=(1,2,4,8,max(1,needed-1),needed,min(len(order),needed+1),len(order))
        for n in sizes:
            if not 1<=n<=len(order):continue
            proposal=tuple(sorted(order[:n]))
            if proposal not in results: results.append(proposal)
    assert len(results)<=24
    return tuple(results)


@dataclass(frozen=True)
class XGoalBundleChoice:
    goal: torch.Tensor # 0=STOP, 1..40 (UE-major, EDF depth 1..4)
    bundle: torch.Tensor | None # 0=SKIP, 1..n deterministic proposals
    bundle_incidence: torch.Tensor # [18] boolean
    logp: torch.Tensor
    entropy: torch.Tensor
    proposals: tuple[tuple[int,...],...]
    goal_logp: torch.Tensor
    bundle_logp: torch.Tensor
    goal_entropy: torch.Tensor
    bundle_entropy: torch.Tensor


class XGoalBundleHead(nn.Module):
    """One conditional X goal+bundle decision; caller handles up to 4 rounds."""
    def __init__(self):
        super().__init__()
        self.encoder=REncoderE64()
        self.packet=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.goal_embed=nn.Sequential(nn.Linear(104,64),nn.SiLU())
        self.goal_score=nn.Linear(64,1)
        self.goal_stop=nn.Parameter(torch.zeros(()))
        self.goal_stop_embedding=nn.Parameter(torch.zeros(64))
        self.register_buffer('legacy_goal_scores',torch.tensor(False))
        self.global_context=nn.Linear(64,64)
        self.allocation_context=nn.Linear(4,64)
        self.goal_projection=nn.Linear(104,32)
        self.bundle_score=nn.Sequential(nn.Linear(168,64),nn.SiLU(),nn.Linear(64,1))
        self.bundle_skip=nn.Parameter(torch.zeros(()))

    def _load_from_state_dict(self,state_dict,prefix,*args):
        # Historical checkpoints stored only a scalar STOP logit. Preserve the
        # complete historical head, including its candidate activation order.
        embedding=prefix+'goal_stop_embedding'
        legacy=prefix+'legacy_goal_scores'
        if embedding not in state_dict and legacy not in state_dict and prefix+'goal_stop' in state_dict:
            state_dict=dict(state_dict)
            state_dict[embedding]=torch.zeros_like(self.goal_stop_embedding)
            state_dict[legacy]=torch.ones_like(self.legacy_goal_scores)
        super()._load_from_state_dict(state_dict,prefix,*args)

    def goal_logits(self,input_goal,context):
        raw=self.goal_score(F.silu(self.goal_embed[0](input_goal)+context)).flatten()
        stop=self.goal_score(F.silu(self.goal_stop_embedding+context)).reshape(())+self.goal_stop
        return torch.cat((stop.reshape(1),raw))

    @staticmethod
    def goal_masks(obs,targeted,raw_prefix_bytes):
        packet_valid=obs.packet_valid & obs.ue_valid[:,None] & obs.eligible[:,None]
        exists=(obs.rbg[:,2]>.5)[None,:]&obs.ue_valid[:,None]
        if raw_prefix_bytes.shape!=(10,4) or not bool(torch.isfinite(raw_prefix_bytes).all()) or bool((raw_prefix_bytes<0).any()):
            raise ValueError('X requires exact public EDF prefix demand [10,4] in BYTES')
        legal=packet_valid & (raw_prefix_bytes>0)
        legal=legal & (~targeted[:,None]) & exists.any(-1)[:,None]
        # Later depth valid only if all prefix packets are present.
        return legal & packet_valid.to(torch.int32).cumprod(dim=1).bool()

    def single_round(self,obs,*,targeted,used,raw_prefix_bytes,nominal_bytes,goal=None,bundle=None,greedy=False,generator=None,cache=None,goal_legal_override=None):
        obs.validate()
        if targeted.shape!=(10,) or targeted.dtype!=torch.bool or used.shape!=(18,10) or used.dtype!=torch.bool:
            raise ValueError('Invalid current X prefix')
        if nominal_bytes.shape!=(10,18) or not bool(torch.isfinite(nominal_bytes).all()) or bool((nominal_bytes<0).any()):
            raise ValueError('X requires reported nominal payload [10,18] in BYTES')
        ue,rb,ctx=self.encoder(obs) if cache is None else cache
        packets=self.packet(obs.packet)
        # Eight per-goal causal features from current packet/UE tensors.
        scale=math.log1p(2**20)
        lb=lambda x: torch.log1p(x.clamp_min(0)).clamp_max(scale)/scale
        original=torch.expm1(obs.packet[:,:,0]*scale)*obs.packet_valid
        slack=obs.packet[:,:,4].masked_fill(~obs.packet_valid,1.).cummin(1).values
        goal_feat=torch.stack((lb(raw_prefix_bytes),obs.packet[:,:,6],slack,
            lb(original.cumsum(1)),obs.packet[:,:,8].cummax(1).values,
            obs.ue[:,7,None].expand(-1,4),
            torch.arange(1,5,device=ue.device,dtype=ue.dtype)[None,:].expand(10,-1)/4,
            (raw_prefix_bytes>0).to(ue.dtype)),dim=-1)
        summary=torch.stack((used.float().sum()/(18*8),used.any(1).float().mean(),
                              targeted.float().mean(),(used*obs.ranks[None]).sum()/(18*16)))
        allocation_context=self.allocation_context(summary)
        input_goal=torch.cat((ue[:,None,:].expand(-1,4,-1),packets,goal_feat),dim=-1)
        if bool(self.legacy_goal_scores):
            # Preserve the addition order of the deployed floating-point graph.
            raw=self.goal_score(F.silu(self.goal_embed(input_goal)+self.global_context(ctx)[None,None,:]+allocation_context)).flatten()
            logits=torch.cat((self.goal_stop.reshape(1),raw))
        else:
            logits=self.goal_logits(input_goal,self.global_context(ctx)+allocation_context)
        goal_legal=self.goal_masks(obs,targeted,raw_prefix_bytes)
        if goal_legal_override is not None:
            if goal_legal_override.shape!=(10,4) or goal_legal_override.dtype!=torch.bool:
                raise ValueError("X overridden goal legality must be [10,4] bool")
            if bool((goal_legal_override&~goal_legal).any()):
                raise ValueError("X cannot add invalid goal through legality override")
            goal_legal=goal_legal_override
        legal=torch.cat((torch.ones(1,dtype=torch.bool,device=ue.device),goal_legal.flatten()))
        choice,goal_lp,goal_e=masked_choice(logits,legal,goal,greedy=greedy,generator=generator)
        zero=torch.zeros(18,dtype=torch.bool,device=ue.device)
        if int(choice)==0:
            if bundle is not None: raise ValueError('No bundle after goal STOP')
            return XGoalBundleChoice(choice,None,zero,goal_lp,goal_e,(),goal_lp,goal_lp.new_zeros(()),goal_e,goal_e.new_zeros(()))
        u=(int(choice)-1)//4; d=(int(choice)-1)%4
        streams=(used*obs.ranks[None,:]).sum(-1)
        free=(obs.rbg[:,2]>.5)&(~used[:,u])&(used.sum(-1)<8)&((streams+obs.ranks[u])<=16)
        # Caller provides nonprivileged nominal PHY bytes and exact public EDF demand.
        nominal=nominal_bytes[u]
        age=obs.edge[u,:,2].clamp_min(0)*32
        error=torch.where(obs.edge_valid[u],obs.edge[u,:,3].clamp(0,1),1.)
        # Max reported partner overlap, masking invalid pair reports.
        pair_valid=obs.pair[:,u,:,2]>.5
        partners=(used.to(obs.pair.dtype)*obs.pair[:,u,:,0]*pair_valid).amax(-1)
        demand=float(raw_prefix_bytes[u,d])
        proposals=propose_bundles(nominal=nominal,age=age,error=error,overlap=partners,
                                   legal=free,demand=demand)
        options=[zero]+[torch.zeros_like(zero).scatter(0,torch.tensor(p,device=ue.device),True) for p in proposals]
        scores=[self.bundle_skip]
        for incidence in options[1:]:
            select=rb[incidence].mean(0)
            g=self.goal_projection(input_goal[u,d])
            feats=torch.stack((incidence.float().sum()/18,lb(nominal[incidence].sum()),
                               (nominal[incidence].sum()/(demand+1e-6)).clamp(0,2)/2,
                               age[incidence].max()/32,error[incidence].mean(),
                               partners[incidence].max(),
                               (16.-(used*obs.ranks).sum(-1).float()[incidence].mean())/16,
                               (incidence.nonzero().max()-incidence.nonzero().min()).float()/18))
            inp=torch.cat((select,ue[u],g,feats),dim=0)
            assert inp.shape==(168,)
            scores.append(self.bundle_score[2](F.silu(self.bundle_score[0](inp)+allocation_context)).squeeze())
        bs=torch.stack(scores)
        bi,blp,be=masked_choice(bs,torch.ones_like(bs,dtype=torch.bool),bundle,
                                greedy=greedy,generator=generator)
        return XGoalBundleChoice(choice,bi,options[int(bi)],goal_lp+blp,goal_e+be,proposals,goal_lp,blp,goal_e,be)
