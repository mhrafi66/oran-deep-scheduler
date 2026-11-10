"""Read-only audit of W's exact 1,013-category masked action law.

Empty group (catalogue ID 0) is ALWAYS legal.  Distinguish an empty
argmax from there being no legal nonempty action. This module NEVER edits
logits, masks, sampled traces, or the physical allocation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import math
import torch
from torch.nn import functional as F
from .w_actor import WWholeGroupActor


@dataclass(frozen=True)
class WGroupDecisionStats:
    tti: int
    legal_nonempty_rbgs: int
    forced_empty_rbgs: int
    empty_argmax_rbgs: int
    nonempty_argmax_rbgs: int
    mean_empty_probability: float | None
    mean_nonempty_probability: float | None
    mean_empty_logit_margin: float | None
    mean_expected_group_size: float | None
    mean_entropy_nats: float | None
    max_logit_abs: float


def audit_w_logits(actor: WWholeGroupActor, obs, logits: torch.Tensor) -> WGroupDecisionStats:
    if not isinstance(actor, WWholeGroupActor):
        raise TypeError('Exact W diagnostic requires WWholeGroupActor')
    if logits.shape != (18,1013) or not bool(torch.isfinite(logits).all()):
        raise ValueError('W logits must be finite [18,1013]')
    legal = actor.valid_groups(obs)
    if legal.shape != logits.shape or not bool(legal[:,0].all()):
        raise ValueError('W legality/empty catalogue contract violated')
    legal_nonempty = legal[:,1:].any(-1)
    greedy_indices = logits.masked_fill(~legal,float('-inf')).argmax(-1)
    margined = logits.masked_fill(~legal,float('-inf'))
    logp = F.log_softmax(margined,dim=-1)
    p = logp.exp().masked_fill(~legal,0.)
    if not bool(torch.isfinite(p).all()) or not bool(torch.allclose(p.sum(-1),torch.ones(18,device=p.device),atol=2e-5)):
        raise ValueError('W masked probability normalization failed')
    group_sizes = actor.catalogue.to(device=p.device).sum(-1).to(p.dtype)
    active = legal_nonempty
    count=int(active.sum())
    def mean_or_none(v):
        return float(v[active].mean().detach().cpu()) if count else None
    best_nonempty = margined[:,1:].amax(-1)
    margin = logits[:,0] - best_nonempty
    entropy = -(p * logp.masked_fill(~legal,0.)).sum(-1)
    expected_size = (p * group_sizes[None,:]).sum(-1)
    return WGroupDecisionStats(
        tti=int(obs.tti_index),
        legal_nonempty_rbgs=count,
        forced_empty_rbgs=18-count,
        empty_argmax_rbgs=int((active & (greedy_indices==0)).sum()),
        nonempty_argmax_rbgs=int((active & (greedy_indices!=0)).sum()),
        mean_empty_probability=mean_or_none(p[:,0]),
        mean_nonempty_probability=mean_or_none(1-p[:,0]),
        mean_empty_logit_margin=mean_or_none(margin),
        mean_expected_group_size=mean_or_none(expected_size),
        mean_entropy_nats=mean_or_none(entropy),
        max_logit_abs=float(logits.detach().abs().max().cpu()),
    )


def summarize_w_diagnostics(records: list[WGroupDecisionStats]) -> dict:
    """Aggregate by the number of RBG decisions with executable service."""
    valid=sum(r.legal_nonempty_rbgs for r in records)
    forced=sum(r.forced_empty_rbgs for r in records)
    result=dict(
        observed_cell_ttis=len(records),
        legal_nonempty_rbg_decisions=valid,
        forced_empty_rbg_decisions=forced,
        greedy_empty_despite_legal_nonempty=sum(r.empty_argmax_rbgs for r in records),
        greedy_nonempty_decisions=sum(r.nonempty_argmax_rbgs for r in records),
    )
    for attr in ('mean_empty_probability','mean_nonempty_probability',
                 'mean_empty_logit_margin','mean_expected_group_size','mean_entropy_nats'):
        result[attr] = (sum(getattr(r,attr)*r.legal_nonempty_rbgs for r in records
                            if r.legal_nonempty_rbgs)
                        /valid if valid else None)
    result['max_abs_logit'] = max((r.max_logit_abs for r in records), default=None)
    result['classification'] = (
        'NO_NONEMPTY_LEGAL_ACTIONS' if not valid else
        'GREEDY_EMPTY_ARGMAX' if result['greedy_empty_despite_legal_nonempty']==valid else
        'PARTIAL_GREEDY_EMPTY' if result['greedy_empty_despite_legal_nonempty'] else
        'GREEDY_NONEMPTY'
    )
    return result


class WReadOnlyLogitRecorder:
    """Monkeypatch only this actor instance's logits, then restore it.

    Original logits returned by the actual forward path are passed unchanged;
    no RNG calls or score modifications. Use one recorder per actor.
    """
    def __init__(self, actor: WWholeGroupActor):
        if not isinstance(actor,WWholeGroupActor):
            raise TypeError('Expected W actor')
        self.actor=actor
        self.records=[]
        self._before=None
        self._had_override=False

    def __enter__(self):
        self._had_override='logits' in self.actor.__dict__
        self._before=self.actor.logits
        original=self._before
        def wrapped(obs):
            logits=original(obs)
            with torch.no_grad():
                self.records.append(audit_w_logits(self.actor,obs,logits))
            return logits
        self.actor.logits=wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._had_override:
            self.actor.logits=self._before
        else:
            self.actor.__dict__.pop('logits',None)
        return False
