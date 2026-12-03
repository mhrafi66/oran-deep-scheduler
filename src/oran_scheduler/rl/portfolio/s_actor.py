"""S: eight stages x two interleaved nine-RBG conditional rounds.

Reuses the established causal E64/D64 network and R legality constraints.
Each round conditions on ALL already committed incidence. Exact replay law.
S sampled MPO/twin Q learning and full-world replay are separate modules.
"""
import torch
from torch import nn
from oran_scheduler.rl.phase6_r_actor import REncoderE64, RDecoderD64, RRelationalActor
from .common import PortfolioTrace, masked_choice, incidence_to_allocation

FIRST = tuple(range(0,18,2))
SECOND = tuple(range(1,18,2))

class SConditionalActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=REncoderE64()
        self.decoder=RDecoderD64()
        self.round_context=nn.Linear(3,64)

    def rollout(self, obs, *, actions=None, greedy=False, generator=None):
        obs.validate()
        if actions is not None and (actions.shape != (8,2,9) or actions.device!=obs.ue.device):
            raise ValueError('S replay must be [8,2,9] on observation device')
        cache=self.encoder(obs)
        used=torch.zeros((18,10),dtype=torch.bool,device=obs.ue.device)
        stopped=torch.zeros(18,dtype=torch.bool,device=obs.ue.device)
        choices=[]; masks=[]; logps=[]; entropies=[]; raw_logits=[]
        for j in range(8):
            a_j=[]; l_j=[]; p_j=[]; e_j=[]
            for b, bands in enumerate((FIRST,SECOND)):
                ix=torch.tensor(bands,device=obs.ue.device,dtype=torch.long)
                legal=RRelationalActor._legal(obs,used,stopped).index_select(0,ix)
                context = self.round_context(obs.ue.new_tensor([j/8., float(b==0), float(b==1)]))
                logits=self.decoder(obs,cache,used,j,dynamic_context=context).index_select(0,ix)
                raw_logits.append(logits)
                replay=None if actions is None else actions[j,b]
                chosen,lp,entropy=masked_choice(logits,legal,replay,greedy=greedy,generator=generator)
                a_j.append(chosen); l_j.append(legal); p_j.append(lp.sum()); e_j.append(entropy.sum())
                candidate=chosen>0
                fill=torch.zeros((9,10),dtype=torch.bool,device=used.device)
                fill=fill.scatter(1,(chosen-1).clamp_min(0)[:,None],candidate[:,None])
                used=used.clone(); used[ix]=used[ix] | fill
                stopped=stopped.clone(); stopped[ix]=stopped[ix] | (chosen==0)
            choices.append(torch.stack(a_j))
            masks.append(torch.stack(l_j))
            logps.append(torch.stack(p_j))
            entropies.append(torch.stack(e_j))
        acts=torch.stack(choices)
        comps=torch.stack(logps)
        allocation,decision=incidence_to_allocation(used,obs.candidate_ids)
        return PortfolioTrace(comps.sum(),torch.stack(entropies).sum(),allocation,decision,
                              acts,torch.stack(masks),comps,
                              categorical_logits=torch.stack(raw_logits).reshape(8,2,9,11))

    forward=rollout
