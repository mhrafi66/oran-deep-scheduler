"""T: exact k-subset conditional Bernoulli distribution (T1--T4).

No Gumbel-top-k and no Plackett-Luce substitution; normalization uses
log-space elementary symmetric sums. Selector-to-R allocation integration
and full-pool E64 sharing remain separate engineering tasks.
"""
from dataclasses import dataclass
import torch
from torch import nn


def _forward_logdp(scores: torch.Tensor, k:int):
    n=scores.numel()
    rows=[scores.new_tensor([0.] + [-float('inf')]*k)]
    for i in range(n):
        prev=rows[-1]
        values=[prev[0]]
        for j in range(1,k+1):
            if j>i+1:
                values.append(scores.new_tensor(-float('inf')))
            else:
                values.append(torch.logaddexp(prev[j],scores[i]+prev[j-1]))
        rows.append(torch.stack(values))
    return torch.stack(rows)


@dataclass(frozen=True)
class SubsetLaw:
    logp: torch.Tensor
    logz: torch.Tensor
    chosen: torch.Tensor  # bool, all n users, not only eligible
    k: int


def subset_logz(logits:torch.Tensor,eligible:torch.Tensor,k:int):
    if logits.ndim!=1 or eligible.shape!=logits.shape or eligible.dtype!=torch.bool:
        raise ValueError('Bad selector logits or eligibility')
    if not bool(torch.isfinite(logits).all()):
        raise ValueError('Selector logits must be finite')
    n=int(eligible.sum())
    if not 0<=k<=n: raise ValueError('Impossible cardinality')
    if k==0: return logits.new_zeros(())
    x=logits[eligible]
    x=x-x.mean() # shift-invariant at fixed k and improves log-sum-exp conditioning
    # Log Z(original) = Log Z(centered) + k * mean
    return _forward_logdp(x,k)[n,k]+k*logits[eligible].mean()


def subset_sample(logits:torch.Tensor,eligible:torch.Tensor,k:int,*,
                  chosen=None,greedy=False,generator=None)->SubsetLaw:
    logz=subset_logz(logits,eligible,k)
    ix=torch.where(eligible)[0]
    x=logits[ix]
    if chosen is not None:
        if chosen.shape!=logits.shape or chosen.dtype!=torch.bool or bool((chosen&~eligible).any()) or int(chosen.sum())!=k:
            raise ValueError('Illegal subset replay')
        out=chosen
    elif greedy:
        out=torch.zeros_like(eligible)
        if k: out=out.scatter(0,ix[torch.topk(x,k).indices],True)
    else:
        out=torch.zeros_like(eligible)
        if k:
            centered=x-x.mean()
            dp=_forward_logdp(centered,k)
            need=k
            for i in range(len(ix)-1,-1,-1):
                if need==0: break
                if need==i+1:
                    select=True
                else:
                    log_in=centered[i]+dp[i,need-1]-dp[i+1,need]
                    p=log_in.exp().clamp(0.,1.)
                    select=bool(torch.rand((),device=logits.device,generator=generator)<p)
                if select:
                    out=out.scatter(0,ix[i:i+1],True)
                    need-=1
            assert need==0
    return SubsetLaw(logits[out].sum()-logz,logz,out,k)


def subset_marginals(logits,eligible,k):
    """Exact inclusion probabilities by log-space forward/suffix DP."""
    indices=torch.where(eligible)[0]
    x=logits[indices]
    n=len(x)
    if not 0<=k<=n: raise ValueError('Impossible cardinality')
    result=logits.new_zeros(logits.shape)
    if k==0: return result
    if k==n: return result.scatter(0,indices,torch.ones_like(x))
    forward=_forward_logdp(x,k)
    backward=_forward_logdp(x.flip(0),k)
    logz=forward[-1,k]
    marg=[]
    for i in range(n):
        terms=[forward[i,j]+backward[n-i-1,k-1-j] for j in range(k)]
        prob=(x[i]+torch.logsumexp(torch.stack(terms),dim=0)-logz).exp()
        marg.append(prob)
    return result.scatter(0,indices,torch.stack(marg))


def subset_entropy(logits,eligible,k):
    return subset_logz(logits,eligible,k)-(subset_marginals(logits,eligible,k)*logits).sum()


def subset_kl(old_logits,new_logits,eligible,k):
    """Exact KL(old || new) under conditional k-Bernoulli law."""
    return (subset_logz(new_logits,eligible,k)-subset_logz(old_logits,eligible,k)
            +(subset_marginals(old_logits,eligible,k)*(old_logits-new_logits)).sum())


class TShortlistScores(nn.Module):
    """Causal 40-UE selector scoring head; incomplete until shared E64-59 integration."""
    def __init__(self):
        super().__init__()
        self.ue=nn.Sequential(nn.Linear(16,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.global_features=nn.Linear(12,64)
        self.score=nn.Sequential(nn.Linear(128,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,full):
        full.require_radio()
        if full.ue.shape!=(40,16) or full.ue_valid.shape!=(40,):
            raise ValueError('T requires complete 40 UE pool')
        emb=self.ue(full.ue)
        good=full.ue_valid
        context=(emb*good[:,None]).sum(0)/good.sum().clamp_min(1) + self.global_features(full.global_features)
        return self.score(torch.cat((emb,context[None,:].expand_as(emb)),dim=-1)).squeeze(-1)

@dataclass(frozen=True)
class THierarchicalTrace:
    subset: SubsetLaw
    allocation_trace: object
    logp: torch.Tensor
    selected_ids: tuple[int, ...]


class TTwoLevelPrototype(nn.Module):
    """Functional T shortlist -> R allocator baseline, NOT frozen T E64 sharing.

    This demonstrates exact end-to-end conditional subset*allocation likelihood
    and stable selected-ID mapping without changing the 40-UE service ledger.
    The final Phase-IV T must replace the double encoder with shared E64-59.
    """
    def __init__(self):
        super().__init__()
        from oran_scheduler.rl.phase6_r_actor import RRelationalActor
        self.selector=TShortlistScores()
        self.allocator=RRelationalActor()

    def forward(self,full,*,greedy=False,subset=None,allocation_actions=None,
                generator=None,required_retries=()):
        from oran_scheduler.rl.phase6_r_actor import from_phase4
        full.require_radio()
        retries=tuple(int(u) for u in required_retries)
        if len(retries)!=len(set(retries)) or len(retries)>10 or any(
                not 0<=u<40 or not bool(full.ue_valid[u]) for u in retries):
            raise ValueError('T required HARQ retries must be distinct admitted UE IDs')
        logits=self.selector(full)
        forced=torch.zeros(40,dtype=torch.bool,device=logits.device)
        if retries:
            forced=torch.zeros_like(forced).scatter(0,torch.as_tensor(retries,device=logits.device),True)
        # Retransmission obligations are mandatory regardless of new-data eligibility.
        # Use the exact k-subset distribution only on optional users, conditional
        # on forced retry membership; no probability mass is assigned to retries.
        eligible=full.ue_valid&full.eligible&~forced
        k=min(10,int(eligible.sum())+len(retries))
        chosen_optional=subset_sample(logits,eligible,k-len(retries),chosen=subset,
                                      greedy=greedy,generator=generator)
        combined=forced|chosen_optional.chosen
        indices=tuple(int(i) for i in torch.where(combined)[0].tolist())
        gathered=from_phase4(full,indices)
        alloc=self.allocator.rollout(gathered,actions=allocation_actions,greedy=greedy,generator=generator)
        return THierarchicalTrace(chosen_optional,alloc,chosen_optional.logp+alloc.logp,indices)
