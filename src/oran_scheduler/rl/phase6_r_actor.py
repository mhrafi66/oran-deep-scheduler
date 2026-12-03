"""Phase VI / R: causal relational actor and exact eight-stage trace.

One local cell, one physical TTI, ten PF-selected UE slots and 18 RBGs.
NO physical clock / PHY / packet state is advanced by this module.
The training-only V64 critic and PPO learner are deliberately NOT here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from oran_scheduler.schedulers.allocation import CellAllocation, validate_cell_allocation
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision

K, M, STAGES, ACTIONS, WIDTH = 10, 18, 8, 11, 64


def _check(t: torch.Tensor, shape: tuple[int, ...], name: str, *, boolean: bool = False):
    if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape:
        raise ValueError(f'{name} must have shape {shape}')
    if boolean:
        if t.dtype != torch.bool:
            raise TypeError(f'{name} must be boolean')
    elif not t.is_floating_point() or not bool(torch.isfinite(t).all()):
        raise ValueError(f'{name} must be finite and floating')


@dataclass(frozen=True)
class RObservation:
    ue: torch.Tensor                   # [10,16]
    packet: torch.Tensor               # [10,4,14]
    packet_valid: torch.Tensor         # [10,4]
    history: torch.Tensor              # [10,8,6]
    history_valid: torch.Tensor        # [10,8]
    edge: torch.Tensor                 # [10,18,8]
    edge_valid: torch.Tensor           # [10,18]
    pair: torch.Tensor                 # [18,10,10,4]
    rbg: torch.Tensor                  # [18,6]
    global_features: torch.Tensor      # [12]
    ue_valid: torch.Tensor             # [10]
    eligible: torch.Tensor             # [10]
    ranks: torch.Tensor                # [10] int, causal RI fallback = 1
    candidate_ids: tuple[int, ...]     # [10], physical full-pool UE IDs or -1 padding
    tti_index: int
    report_tti: int
    radio_source_id: str

    def validate(self):
        for name, shape in (
            ('ue',(K,16)), ('packet',(K,4,14)), ('history',(K,8,6)),
            ('edge',(K,M,8)), ('pair',(M,K,K,4)), ('rbg',(M,6)),
            ('global_features',(12,))):
            _check(getattr(self, name), shape, name)
        for name, shape in (
            ('packet_valid',(K,4)), ('history_valid',(K,8)),
            ('edge_valid',(K,M)), ('ue_valid',(K,)), ('eligible',(K,))):
            _check(getattr(self,name), shape, name, boolean=True)
        if self.ranks.shape != (K,) or self.ranks.dtype not in (torch.int32,torch.int64):
            raise ValueError('ranks must be ten integers')
        if bool(((self.ranks < 0) | (self.ranks > 2)).any()):
            raise ValueError('ranks outside {0,1,2}')
        if len(self.candidate_ids) != K or any(type(x) is not int or x < -1 or x >= 40 for x in self.candidate_ids):
            raise ValueError('candidate_ids must contain ten stable full-pool UE IDs or -1')
        active = [x for x in self.candidate_ids if x >= 0]
        if len(active) != len(set(active)):
            raise ValueError('Duplicate full-pool UE ID in shortlist')
        if tuple(x >= 0 for x in self.candidate_ids) != tuple(self.ue_valid.cpu().tolist()):
            raise ValueError('Candidate IDs and validity masks disagree')
        if bool((self.eligible & ~self.ue_valid).any()) or bool((self.ue_valid & (self.ranks < 1)).any()):
            raise ValueError('Padded UE eligible or active UE lacks a valid rank')
        if not bool((self.ranks[~self.ue_valid] == 0).all()):
            raise ValueError('Padded ranks must be zero')
        if bool((self.packet_valid & ~self.ue_valid[:,None]).any()) or bool(
                (self.history_valid & ~self.ue_valid[:,None]).any()):
            raise ValueError('Padded UE has valid packet or history')
        if self.report_tti > self.tti_index or self.report_tti < 0:
            raise ValueError('Future or invalid radio report')
        if not self.radio_source_id.startswith('published:'):
            raise ValueError('R only accepts explicitly published report-derived features')
        if bool((self.edge_valid & ~self.ue_valid[:,None]).any()):
            raise ValueError('Padded UE has valid radio edge')
        if bool((self.rbg[:,2] < 0).any()) or bool((self.rbg[:,2] > 1).any()):
            raise ValueError('RBG availability outside [0,1]')
        d = self.ue.device
        if any(getattr(self, name).device != d for name in (
            'packet','packet_valid','history','history_valid','edge','edge_valid',
            'pair','rbg','global_features','ue_valid','eligible','ranks')):
            raise ValueError('All R actor tensors must be on one device')

    def to(self, device: torch.device | str) -> 'RObservation':
        names = ('ue','packet','packet_valid','history','history_valid','edge',
                 'edge_valid','pair','rbg','global_features','ue_valid','eligible','ranks')
        return RObservation(**{n: getattr(self,n).to(device) for n in names},
                            candidate_ids=self.candidate_ids,tti_index=self.tti_index,
                            report_tti=self.report_tti,radio_source_id=self.radio_source_id)


def from_phase4(tensors: Phase4CausalTensors, candidate_ids: Sequence[int]) -> RObservation:
    """Gather ONLY the ten local actor rows; full-pool stays for training critic.

    Reported RI is read from causal column 10 (RI/2). If a report is absent,
    a rank-one fallback is declared. No hidden current channel is consulted.
    """
    tensors.require_radio()
    ids = tuple(int(x) for x in candidate_ids)
    if len(ids) > K or any(x < 0 or x >= 40 for x in ids):
        raise ValueError('Shortlist must have <=10 valid full-pool identifiers')
    if len(ids) != len(set(ids)) or any(not bool(tensors.ue_valid[x]) for x in ids):
        raise ValueError('Shortlist contains duplicate or nonadmitted user')
    ids += (-1,) * (K-len(ids))
    device = tensors.ue.device
    indices = torch.as_tensor([max(x,0) for x in ids], dtype=torch.long, device=device)
    valid = torch.as_tensor([x>=0 for x in ids], dtype=torch.bool, device=device)
    def rows(t: torch.Tensor):
        v = t.index_select(0,indices).clone()
        return v.masked_fill((~valid).reshape(K,*([1]*(v.ndim-1))),0)
    ue = rows(tensors.ue)
    packet = rows(tensors.packet)
    pvalid = rows(tensors.packet_valid)
    history = rows(tensors.history)
    hvalid = rows(tensors.history_valid)
    edge = rows(tensors.edge)
    edge_valid = rows(tensors.edge_valid)
    elig = rows(tensors.eligible)
    # pair [RBG, full UE, full UE, channels]
    pair = tensors.pair.index_select(1,indices).index_select(2,indices).clone()
    pair = pair.masked_fill(~(valid[:,None] & valid[None,:])[None,:,:,None],0.)
    ranks = torch.zeros(K,dtype=torch.long,device=device)
    for i, is_valid in enumerate(valid.tolist()):
        if is_valid:
            # This is RI from the published report, not a rank calculated from true H.
            missing = bool(ue[i,12] >= .5)
            ranks[i] = 1 if missing else max(1,min(2,int(round(float(ue[i,10])*2))))
    result = RObservation(
        ue,packet,pvalid,history,hvalid,edge,edge_valid,pair,
        tensors.rbg.clone(),tensors.global_features.clone(),valid,elig,ranks,
        ids,tensors.tti_index,tensors.report_tti or 0,tensors.radio_source_id or '',
    )
    result.validate()
    return result


class _RelationalBlock(nn.Module):
    """Pre-LN typed attention: explicit per-head reported pair/edge biases."""
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ln2 = nn.LayerNorm(WIDTH)
        self.ff1 = nn.Linear(WIDTH,128)
        self.ff2 = nn.Linear(128,WIDTH)
        self.typed_bias = nn.Parameter(torch.zeros(3,3,4))
        self.pair_bias = nn.Linear(4,4, bias=False)
        self.edge_bias = nn.Linear(8,4, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, obs: RObservation):
        n = obs.ue.shape[0]
        t = n+M+1
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(t,3,4,16)
        q,k,v = qkv.unbind(dim=1)
        scores = torch.einsum('thd,shd->hts', q,k) * (16**-.5)
        typ = torch.tensor([0]*n + [1]*M + [2],device=x.device)
        bias = self.typed_bias[typ[:,None],typ[None,:]].permute(2,0,1).clone()
        # Validity-gated mean of per-band reported subspace correlations.
        pvalid = obs.pair[...,2] > .5
        numer = (obs.pair*pvalid[...,None]).sum(dim=0)
        denom = pvalid.sum(dim=0).clamp_min(1)[...,None]
        pb = self.pair_bias(numer/denom).permute(2,0,1)
        eb = self.edge_bias(obs.edge).permute(2,0,1)
        bias[:,:n,:n] += pb
        bias[:,:n,n:n+M] += eb
        bias[:,n:n+M,:n] += eb.transpose(-2,-1)
        scores = scores + bias
        scores = scores.masked_fill(~valid[None,None,:],torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores,dim=-1)
        a = torch.einsum('hts,shd->thd',weights,v).reshape(t,WIDTH)
        x = x + self.proj(a)
        x = x + self.ff2(F.silu(self.ff1(self.ln2(x))))
        return x * valid[:,None]


class REncoderE64(nn.Module):
    def __init__(self):
        super().__init__()
        self.packet = nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.history = nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.ue = nn.Linear(112,WIDTH)
        self.rbg = nn.Linear(6,WIDTH)
        self.globe = nn.Linear(12,WIDTH)
        self.blocks = nn.ModuleList([_RelationalBlock(),_RelationalBlock()])

    def forward(self, obs: RObservation):
        n = obs.ue.shape[0]
        if n not in (10, 40):
            raise ValueError("E64 requires shortlist or full pool")
        # No padded packet/history may influence a user representation.
        ps = self.packet(obs.packet)
        pv = obs.packet_valid[...,None]
        pmean = (ps*pv).sum(1)/pv.sum(1).clamp_min(1)
        pmax = ps.masked_fill(~pv,torch.finfo(ps.dtype).min).amax(1)
        pmax = torch.where(obs.packet_valid.any(1)[:,None],pmax,torch.zeros_like(pmax))
        hist = (obs.history * obs.history_valid[...,None]).reshape(n,48)
        hh = self.history(hist)
        uu = self.ue(torch.cat([pmean,pmax,hh,obs.ue],dim=-1))
        tokens = torch.cat([uu,self.rbg(obs.rbg),self.globe(obs.global_features)[None]],dim=0)
        valid = torch.cat([obs.ue_valid,torch.ones(M+1,device=uu.device,dtype=torch.bool)])
        tokens = tokens*valid[:,None]
        for block in self.blocks:
            tokens=block(tokens,valid,obs)
        return tokens[:n], tokens[n:n+M], tokens[-1]


class RDecoderD64(nn.Module):
    def __init__(self):
        super().__init__()
        self.ue = nn.Linear(WIDTH,WIDTH)
        self.rbg = nn.Linear(WIDTH,WIDTH)
        self.globe = nn.Linear(WIDTH,WIDTH)
        self.edge = nn.Linear(8,WIDTH)
        self.pair_context = nn.Linear(WIDTH,WIDTH)
        self.prefix = nn.Linear(5,WIDTH)
        self.stage = nn.Linear(1,WIDTH)
        self.stop = nn.Parameter(torch.zeros(WIDTH))
        self.scorer = nn.Sequential(nn.Linear(WIDTH,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self, obs: RObservation, cache, used: torch.Tensor, stage: int, *, dynamic_context=None):
        ue,rbg,glob=cache
        # used[m,u] is the exact already-committed prefix incidence.
        count = used.to(ue.dtype).sum(-1).clamp_min(1)
        partner = used.to(ue.dtype)@ue / count[:,None]
        # [m,k] per-band max VALID partner overlap.
        pair_valid = obs.pair[...,2] > .5
        overlap = obs.pair[...,0].masked_fill(~pair_valid,0.)
        overlap = overlap.masked_fill(~used[:,None,:],0.)
        max_pair = overlap.amax(dim=-1)
        assigned = used.sum(0).to(ue.dtype)[None,:].expand(M,K)/M
        available_slots = ((STAGES-used.sum(-1)).clamp_min(0).to(ue.dtype)/STAGES)[:,None].expand(M,K)
        used_streams = (used.to(obs.ranks.dtype) * obs.ranks.unsqueeze(0)).sum(dim=-1)
        remaining_streams = ((16-used_streams).clamp_min(0).to(ue.dtype)/16)[:,None].expand(M,K)
        prefix = torch.stack([used.to(ue.dtype),assigned,max_pair,available_slots,remaining_streams],dim=-1)
        stage_features=torch.full((1,1), (stage+1)/STAGES,device=ue.device,dtype=ue.dtype)
        common=(self.rbg(rbg)[:,None,:]+self.globe(glob)[None,None,:]
                +self.pair_context(partner)[:,None,:]+self.stage(stage_features)[None,:,:])
        if dynamic_context is not None:
            common = common + dynamic_context.reshape(1,1,WIDTH)
        cand=common+self.ue(ue)[None,:,:]+self.edge(obs.edge).permute(1,0,2)+self.prefix(prefix)
        candidate_logits=self.scorer(F.silu(cand)).squeeze(-1)
        stop_logits=self.scorer(F.silu(common.squeeze(1)+self.stop[None,:])).squeeze(-1)
        return torch.cat([stop_logits[:,None],candidate_logits],dim=-1)


@dataclass(frozen=True)
class RTrace:
    actions: torch.Tensor         # [8,18], categorical 0=STOP, 1..10 user index+1
    legal_masks: torch.Tensor     # [8,18,11]
    stage_logp: torch.Tensor      # [8], joint log-probability across 18 RBGs
    stage_entropy: torch.Tensor   # [8], sum across 18 RBGs
    logp: torch.Tensor           # scalar, includes only genuine sampled choices
    allocation: CellAllocation   # [8,18], -1 STOP, 0..9 candidates
    decision: DownlinkSchedulingDecision


class RRelationalActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = REncoderE64()
        self.decoder = RDecoderD64()

    @staticmethod
    def _legal(obs: RObservation, used: torch.Tensor, stopped: torch.Tensor):
        # RBG2 = public new-data available. HARQ reservations already reflected.
        open_band=(obs.rbg[:,2] > .5) & ~stopped & (used.sum(-1)<STAGES)
        slots=(used.to(obs.ranks.dtype) * obs.ranks.unsqueeze(0)).sum(dim=-1)
        legal_ues=(obs.ue_valid & obs.eligible)[None,:] & ~used
        # Missing reports use the shared public open-loop transmission rule.
        legal_ues &= open_band[:,None]
        legal_ues &= ((slots[:,None]+obs.ranks[None,:])<=16)
        # STOP is always legal and becomes the only legal action after closure.
        return torch.cat([torch.ones(M,1,dtype=torch.bool,device=used.device),legal_ues],dim=-1)

    def rollout(self, obs: RObservation, *, actions: torch.Tensor | None = None,
                greedy: bool = False, generator: torch.Generator | None = None,
                encoded_cache=None) -> RTrace:
        obs.validate()
        if actions is not None:
            if actions.shape!=(STAGES,M) or actions.dtype not in (torch.int32,torch.int64):
                raise ValueError('Replayed actions must have integer shape [8,18]')
            if actions.device!=obs.ue.device:
                raise ValueError('Replayed actions are on the wrong device')
        cache=self.encoder(obs) if encoded_cache is None else encoded_cache  # ONCE per physical TTI
        used=torch.zeros(M,K,dtype=torch.bool,device=obs.ue.device)
        stopped=torch.zeros(M,dtype=torch.bool,device=obs.ue.device)
        all_actions=[]; all_masks=[]; all_logp=[]; all_entropy=[]
        allocations=[]
        for j in range(STAGES):
            legal=self._legal(obs,used,stopped)
            raw=self.decoder(obs,cache,used,j)
            logits=raw.masked_fill(~legal,torch.finfo(raw.dtype).min)
            lp=F.log_softmax(logits,dim=-1)
            probs=torch.exp(lp)
            if actions is not None:
                chosen=actions[j]
                if bool(((chosen<0)|(chosen>=ACTIONS)).any()):
                    raise ValueError('Out-of-range categorical replay')
            elif greedy:
                chosen=logits.argmax(-1)
            else:
                chosen=torch.multinomial(probs,1,replacement=True,generator=generator).squeeze(-1)
            if not bool(legal.gather(-1,chosen[:,None]).all()):
                raise ValueError(f'Illegal sampled/replayed action at stage {j+1}')
            # Continuing to sample STOP after a prior STOP is deterministic padding.
            forced=stopped | (obs.rbg[:,2]<=.5)
            if bool((forced & (chosen!=0)).any()):
                raise ValueError('Nonabsorbing STOP or unavailable RBG')
            lp_action=lp.gather(-1,chosen[:,None]).squeeze(-1)
            entropy=-(probs * lp.masked_fill(~legal,0.)).sum(-1)
            all_logp.append(lp_action.sum())
            all_entropy.append(entropy.sum())
            all_masks.append(legal)
            all_actions.append(chosen)
            allocations.append(chosen.to(torch.long)-1)
            # No in-place modifications on a tensor needed by decoder autograd.
            is_candidate=(chosen>0)
            chosen_ix=(chosen-1).clamp(min=0)
            new=torch.zeros_like(used).scatter(1,chosen_ix[:,None],is_candidate[:,None])
            used=used|new
            stopped=stopped|(chosen==0)
        cat_actions=torch.stack(all_actions)
        allocation=CellAllocation(torch.stack(allocations))
        validate_cell_allocation(allocation,num_candidates=K)
        return RTrace(cat_actions,torch.stack(all_masks),torch.stack(all_logp),
                      torch.stack(all_entropy),torch.stack(all_logp).sum(),allocation,
                      DownlinkSchedulingDecision(allocation,tuple(i for i in obs.candidate_ids if i>=0),None))

    def forward(self, obs: RObservation, *, greedy: bool = False,
                generator: torch.Generator | None = None) -> RTrace:
        return self.rollout(obs,greedy=greedy,generator=generator)
