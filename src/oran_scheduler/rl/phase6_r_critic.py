"""Architecture R / Slice 2: full-pool, prefix-conditioned V64 (training ONLY).

This module never gets the private Sionna channel, future decode, future ACK, or
candidate-shortlisted tensor. One local cell and 40 full-pool UE identities.
A later slice will add the 21-cell training-only cell-attention aggregator.
The value is conditional on the *previous* allocation prefix, not the next
sampled action: the proper baseline for each internal PPO decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors

USERS, RBGS, WIDTH, COMPONENTS = 40, 18, 64, 44


def _finite(t: torch.Tensor, shape: tuple[int, ...], label: str, *, bool_tensor=False):
    if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape:
        raise ValueError(f"{label} expected shape {shape}")
    if bool_tensor:
        if t.dtype != torch.bool:
            raise TypeError(f"{label} requires bool tensor")
    elif not t.is_floating_point() or not bool(torch.isfinite(t).all()):
        raise ValueError(f"{label} must be finite floating tensor")


@dataclass(frozen=True)
class RPrefixValueInput:
    """Cell's published causal full pool and the committed prefix before next action."""
    full: Phase4CausalTensors
    incidence: torch.Tensor    # [18,40] bool, ALREADY selected, never next action
    stopped: torch.Tensor      # [18] bool; STOP is absorbing
    stage: int                 # 0..8 number of completed spatial stages

    def validate(self):
        p=self.full
        p.require_radio()
        for name, shape in (
            ('ue',(USERS,16)),('packet',(USERS,4,14)),('history',(USERS,8,6)),
            ('edge',(USERS,RBGS,8)),('pair',(RBGS,USERS,USERS,4)),
            ('rbg',(RBGS,6)),('global_features',(12,))):
            _finite(getattr(p,name),shape,name)
        for name, shape in (
            ('ue_valid',(USERS,)),('eligible',(USERS,)),
            ('packet_valid',(USERS,4)),('history_valid',(USERS,8)),
            ('edge_valid',(USERS,RBGS))):
            _finite(getattr(p,name),shape,name,bool_tensor=True)
        _finite(self.incidence,(RBGS,USERS),'incidence',bool_tensor=True)
        _finite(self.stopped,(RBGS,),'stopped',bool_tensor=True)
        if type(self.stage) is not int or not 0 <= self.stage <= 8:
            raise ValueError('stage must be integer 0..8')
        if not isinstance(p.tti_index,int) or p.tti_index < 0 or p.report_tti is None or not (0 <= p.report_tti <= p.tti_index):
            raise ValueError('Only arrived radio reports are permitted')
        if not p.radio_source_id or not p.radio_source_id.startswith('published:'):
            raise ValueError('Radio features must have published provenance')
        d=p.ue.device
        if any(getattr(p,n).device!=d for n in ('packet','packet_valid','history','history_valid',
                     'edge','edge_valid','pair','rbg','global_features','ue_valid','eligible')):
            raise ValueError('Causal tensors must share device')
        if self.incidence.device!=d or self.stopped.device!=d:
            raise ValueError('Prefix and features must share device')
        if bool((self.incidence & ~(p.eligible & p.ue_valid)[None,:]).any()):
            raise ValueError('Prefix contains unadmitted or ineligible UE')
        if bool((p.packet_valid & ~p.ue_valid[:,None]).any()) or bool((p.history_valid & ~p.ue_valid[:,None]).any()):
            raise ValueError('Padded UE contains public packet/history')
        if bool((p.edge_valid & ~p.ue_valid[:,None]).any()):
            raise ValueError('Padded UE contains valid radio edge')
        if bool((self.incidence & (p.rbg[:,2] <= .5)[:,None]).any()):
            raise ValueError('Prefix contains unavailable RBG')
        if bool((self.incidence.sum(-1) > self.stage).any()):
            raise ValueError('More selected users than completed stages')
        if bool((self.incidence.sum(-1) > 8).any()):
            raise ValueError('Too many selected users in a group')
        # Reported RI/2 with rank-one missing-report fallback; never true H.
        active_rank=torch.where(p.ue[:,12]>=.5,1.,torch.clamp(torch.round(p.ue[:,10]*2),1.,2.))
        if bool(((self.incidence.to(active_rank.dtype) * active_rank[None,:]).sum(-1) >16).any()):
            raise ValueError('Prefix exceeds stream budget')

    def to(self, device: str | torch.device):
        p=self.full
        from dataclasses import replace
        tensor_names=('ue','packet','packet_valid','history','history_valid','edge','edge_valid','pair',
                     'rbg','global_features','prefix','ue_valid','eligible')
        q=replace(p,**{n:getattr(p,n).to(device) for n in tensor_names})
        return RPrefixValueInput(q,self.incidence.to(device),self.stopped.to(device),self.stage)


class _FullRelationalBlock(nn.Module):
    def __init__(self, *, action_conditioned: bool):
        super().__init__()
        self.ln1=nn.LayerNorm(WIDTH)
        self.qkv=nn.Linear(WIDTH,3*WIDTH)
        self.proj=nn.Linear(WIDTH,WIDTH)
        self.ln2=nn.LayerNorm(WIDTH)
        self.ff1=nn.Linear(WIDTH,128)
        self.ff2=nn.Linear(128,WIDTH)
        self.typed_bias=nn.Parameter(torch.zeros(3,3,4))
        self.pair_bias=nn.Linear(4,4,bias=False)
        self.edge_bias=nn.Linear(8,4,bias=False)
        self.action_bias=nn.Linear(2,4,bias=False) if action_conditioned else None
        self.action_pair_bias=nn.Linear(6,4,bias=False) if action_conditioned else None

    def forward(self, x, valid, example: RPrefixValueInput):
        p=example.full
        h=self.ln1(x)
        q,k,v=self.qkv(h).reshape(USERS+RBGS+1,3,4,16).unbind(1)
        scores=torch.einsum('thd,shd->hts',q,k)*(16**-.5)
        types=torch.tensor([0]*USERS+[1]*RBGS+[2],device=x.device)
        bias=self.typed_bias[types[:,None],types[None,:]].permute(2,0,1).clone()
        pair_valid=p.pair[...,2]>.5
        pair_mean=(p.pair * pair_valid[...,None]).sum(0)/pair_valid.sum(0).clamp_min(1)[...,None]
        bias[:,:USERS,:USERS]+=self.pair_bias(pair_mean).permute(2,0,1)
        edge_bias=self.edge_bias(p.edge).permute(2,0,1)
        if self.action_bias is not None:
            joint = example.incidence[:,:,None] & example.incidence[:,None,:]
            known = joint & pair_valid
            mean = (p.pair*known[...,None]).sum(0)/known.sum(0).clamp_min(1)[...,None]
            max_overlap = p.pair[...,0].masked_fill(~known,0.).amax(0)
            action_pair = torch.cat((mean,(joint.sum(0)/18)[...,None],max_overlap[...,None]),-1)
            bias[:,:USERS,:USERS] += self.action_pair_bias(action_pair).permute(2,0,1)
            rank=torch.where(p.ue[:,12]>=.5,1.,torch.clamp(torch.round(p.ue[:,10]*2),1.,2.))
            incidence=example.incidence.to(p.ue.dtype)
            augmented=torch.stack((incidence, incidence*rank[None,:]/2),-1)
            edge_bias=edge_bias+self.action_bias(augmented).permute(2,1,0)
        bias[:,:USERS,USERS:USERS+RBGS]+=edge_bias
        bias[:,USERS:USERS+RBGS,:USERS]+=edge_bias.transpose(-2,-1)
        scores=scores+bias
        scores=scores.masked_fill(~valid[None,None,:],torch.finfo(scores.dtype).min)
        attention=torch.softmax(scores,dim=-1)
        z=torch.einsum('hts,shd->thd',attention,v).reshape(USERS+RBGS+1,WIDTH)
        x=x+self.proj(z)
        x=x+self.ff2(F.silu(self.ff1(self.ln2(x))))
        return x*valid[:,None]


class RFullPoolV64(nn.Module):
    """Single-cell 44-component critic; independent actor/critic parameters.

    0 reward, 1..40 UE costs indexed by physical UE ID, 41..43 class costs.
    Critical: no `nn.Linear(40*64,...)` and no fixed-identity UE heads.
    """
    def __init__(self):
        super().__init__()
        self.packet=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.history=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.ue=nn.Linear(112,WIDTH)
        self.rbg=nn.Linear(6,WIDTH)
        self.globe=nn.Linear(12,WIDTH)
        self.encoder_blocks=nn.ModuleList([_FullRelationalBlock(action_conditioned=False) for _ in range(2)])
        self.prefix_ue=nn.Linear(3,WIDTH)
        self.prefix_rbg=nn.Linear(4,WIDTH)
        self.stage=nn.Linear(1,WIDTH)
        self.conditioned_blocks=nn.ModuleList([_FullRelationalBlock(action_conditioned=True) for _ in range(2)])
        self.context=nn.Sequential(nn.Linear(WIDTH*3,WIDTH),nn.SiLU())
        self.reward_head=nn.Sequential(nn.Linear(WIDTH,128),nn.SiLU(),nn.Linear(128,1))
        self.class_head=nn.Sequential(nn.Linear(WIDTH,128),nn.SiLU(),nn.Linear(128,3))
        self.ue_cost_head=nn.Sequential(nn.Linear(WIDTH*2,128),nn.SiLU(),nn.Linear(128,1))

    def _encode(self, e: RPrefixValueInput):
        p=e.full
        packets=self.packet(p.packet)
        valid_pkt=p.packet_valid[...,None]
        mean=(packets*valid_pkt).sum(1)/valid_pkt.sum(1).clamp_min(1)
        max_pkt=packets.masked_fill(~valid_pkt,torch.finfo(packets.dtype).min).amax(1)
        max_pkt=torch.where(p.packet_valid.any(1)[:,None],max_pkt,torch.zeros_like(max_pkt))
        hist=(p.history*p.history_valid[...,None]).reshape(USERS,48)
        encoded_ue=self.ue(torch.cat((mean,max_pkt,self.history(hist),p.ue),dim=-1))
        x=torch.cat((encoded_ue,self.rbg(p.rbg),self.globe(p.global_features)[None,:]),dim=0)
        valid=torch.cat((p.ue_valid,torch.ones(RBGS+1,device=x.device,dtype=torch.bool)))
        x=x*valid[:,None]
        for block in self.encoder_blocks:
            x=block(x,valid,e)
        counts=e.incidence.to(x.dtype).sum(0)
        rank=torch.where(p.ue[:,12]>=.5,1.,torch.clamp(torch.round(p.ue[:,10]*2),1.,2.))
        u_prefix=torch.stack((counts/RBGS,counts*rank/RBGS,
                              p.eligible.to(x.dtype)),dim=-1)
        band_counts=e.incidence.to(x.dtype).sum(-1)
        band_streams=(e.incidence.to(x.dtype)*rank[None,:]).sum(-1)
        m_prefix=torch.stack((band_counts/8,band_streams/16,
                              e.stopped.to(x.dtype),p.rbg[:,2]),dim=-1)
        addition=torch.cat((self.prefix_ue(u_prefix),self.prefix_rbg(m_prefix),
                           self.stage(x.new_tensor([[(e.stage)/8]]))),dim=0)
        x=(x+addition)*valid[:,None]
        for block in self.conditioned_blocks:
            x=block(x,valid,e)
        pooled_ue=(x[:USERS]*p.ue_valid[:,None]).sum(0)/p.ue_valid.sum().clamp_min(1)
        context=self.context(torch.cat((x[-1],pooled_ue,x[USERS:USERS+RBGS].mean(0)),dim=-1))
        return x[:USERS],context

    def forward(self,e: RPrefixValueInput):
        e.validate()
        ue,context=self._encode(e)
        shared=context[None,:].expand(USERS,WIDTH)
        ue_values=self.ue_cost_head(torch.cat((ue,shared),dim=-1)).squeeze(-1)
        ue_values=ue_values*e.full.ue_valid.to(ue_values.dtype)
        reward=self.reward_head(context)
        classes=self.class_head(context)
        values=torch.cat((reward,ue_values,classes))
        assert values.shape==(COMPONENTS,)
        return values

    @staticmethod
    def value_mask(e: RPrefixValueInput):
        """Exclude only padded UE heads, never a genuine admitted idle UE."""
        return torch.cat((torch.ones(1,device=e.incidence.device,dtype=torch.bool),
                          e.full.ue_valid,torch.ones(3,device=e.incidence.device,dtype=torch.bool)))

    @staticmethod
    def masked_mse(predictions: torch.Tensor,targets: torch.Tensor,valid: torch.Tensor):
        if predictions.shape!=targets.shape or predictions.shape!=valid.shape or predictions.shape[-1]!=COMPONENTS:
            raise ValueError('Critic MSE shapes disagree')
        if valid.dtype!=torch.bool:
            raise TypeError('Valid loss mask must be bool')
        if not bool(torch.isfinite(targets).all()) or not bool(torch.isfinite(predictions).all()):
            raise ValueError('Critic MSE requires finite values')
        # Target is explicitly detached; actor and critic must use frozen targets.
        return (((predictions-targets.detach())**2)*valid.to(predictions.dtype)).sum()/COMPONENTS
