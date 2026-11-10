"""W1: EXACT 1,013-category whole-group law at each of 18 RBGs.

Catalogue includes empty and every subset of 1..8 of K=10. Shared group
scorer with no learned group-ID embedding. Computational prototype; a GPU
chunked scoring path and numerical benchmark are still required before rollout.
"""
from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F
from oran_scheduler.rl.phase6_r_actor import REncoderE64
from .common import PortfolioTrace, masked_choice, incidence_to_allocation


def group_catalogue():
    groups=[]
    for size in range(9):
        for combo in combinations(range(10),size):
            row=[False]*10
            for u in combo: row[u]=True
            groups.append(row)
    out=torch.tensor(groups,dtype=torch.bool)
    assert out.shape==(1013,10)
    return out


class WWholeGroupActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=REncoderE64()
        self.member=nn.Sequential(nn.Linear(72,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.pair=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,16),nn.SiLU())
        self.group=nn.Linear(100,32)
        self.rbg=nn.Linear(64,32,bias=False)
        self.context=nn.Linear(64,32,bias=False)
        self.final=nn.Linear(32,1)
        self.register_buffer('catalogue',group_catalogue(),persistent=False)

    def valid_groups(self,obs):
        mem=self.catalogue
        legal_ue=obs.ue_valid & obs.eligible
        available=(obs.rbg[:,2]>.5)
        permitted=legal_ue[None,:]&obs.edge_valid.transpose(0,1)
        bad=torch.einsum('gk,mk->mg',mem.float(),(~permitted).float())>0
        # Rank is an exact integer sum. CUDA does not implement Long @ Long
        # (addmv_impl_cuda); elementwise integer arithmetic works on CPU/GPU.
        ranks=(mem.to(torch.int64)*obs.ranks.to(torch.int64).unsqueeze(0)).sum(-1)
        group_sizes=mem.sum(1)
        good=(~bad)&(ranks[None,:]<=16)&(group_sizes[None,:]<=8)&available[:,None]
        # no-data and reserved bands require empty group only.
        good[:,0]=True
        return good

    def logits(self,obs):
        obs.validate()
        ue,rb,ctx=self.encoder(obs)
        em=self.member(torch.cat((ue[None].expand(18,-1,-1),obs.edge.permute(1,0,2)),dim=-1))
        mem=self.catalogue.to(ue.dtype)
        counts=mem.sum(-1).clamp_min(1)
        sums=torch.einsum('gk,mkd->mgd',mem,em)
        member_max=[]
        for m in range(18):
            mm=em[m][None,:,:].masked_fill(~self.catalogue[:,:,None],torch.finfo(ue.dtype).min)
            v=mm.amax(dim=1)
            member_max.append(torch.where(self.catalogue.any(1)[:,None],v,torch.zeros_like(v)))
        member_max=torch.stack(member_max)
        pairs=self.pair(obs.pair)  # [18,10,10,16]
        offdiag=(~torch.eye(10,dtype=torch.bool,device=mem.device))
        pairmask=self.catalogue[:,:,None] & self.catalogue[:,None,:] & offdiag[None,:,:]
        pc=pairmask.sum((-1,-2)).clamp_min(1).to(ue.dtype)
        pair_mean=torch.einsum('gij,mijd->mgd',pairmask.to(ue.dtype),pairs)/pc[None,:,None]
        pair_max=[]
        for m in range(18):
            # bounded 1013x10x10x16 temporary; CPU-safe, not yet profiled at 21 cells.
            x=pairs[m][None,:,:,:].masked_fill(~pairmask[:,:,:,None],torch.finfo(ue.dtype).min)
            x=x.amax((1,2))
            pair_max.append(torch.where(pairmask.any((1,2))[:,None],x,torch.zeros_like(x)))
        pair_max=torch.stack(pair_max)
        sizes=self.catalogue.sum(-1).to(ue.dtype)
        rank=(mem@obs.ranks.to(ue.dtype))
        # Causal queue/slack only; zeros are valid as declared missing-data defaults.
        backlog=(mem @ obs.ue[:,0].clamp_min(0))
        slack=obs.ue[:,14]
        slack_min=[]
        for g in range(len(mem)):
            value=slack[self.catalogue[g]].min() if bool(self.catalogue[g].any()) else slack.new_zeros(())
            slack_min.append(value)
        slack_min=torch.stack(slack_min)
        extras=torch.stack((sizes/8,rank/16,backlog/10,slack_min),dim=-1)
        extras=extras[None,:,:].expand(18,-1,-1)
        feat=torch.cat((sums,member_max,pair_mean,pair_max,extras),dim=-1)
        assert feat.shape==(18,1013,100)
        return self.final(F.silu(self.group(feat)+self.rbg(rb)[:,None,:]+self.context(ctx)[None,None,:])).squeeze(-1)

    def rollout(self,obs,*,groups=None,greedy=False,generator=None):
        logits=self.logits(obs)
        valid=self.valid_groups(obs)
        indices,lp,ent=masked_choice(logits,valid,groups,greedy=greedy,generator=generator)
        used=self.catalogue[indices]
        allocation,decision=incidence_to_allocation(used,obs.candidate_ids)
        return PortfolioTrace(lp.sum(),ent.sum(),allocation,decision,indices,valid,lp)

    forward=rollout


def vmpo_weights(advantages,eta=1.0, fraction=.5):
    """Top-half selection and positive exponential weights on full traces."""
    if advantages.ndim!=1 or advantages.numel()<2 or eta<=0:
        raise ValueError('Need >=2 complete-trajectory advantages and eta>0')
    count=max(1,int(advantages.numel()*fraction))
    order=torch.topk(advantages,count).indices
    weights=torch.zeros_like(advantages)
    weights=weights.scatter(0,order,torch.softmax(advantages[order].detach()/eta,dim=0))
    return weights
