"""Fixed causal histories/prefixes, native argmax; no decoder modification."""
import torch
from dataclasses import fields, replace
from ..t_subset import subset_marginals,subset_sample


@torch.no_grad()
def preference_probe(actor,trajectory):
    rows=[];device=next(actor.parameters()).device
    for record in trajectory.records:
        for cell,s in sorted(record.actors.items()):
            obs=s.observation.to(device);arch=s.architecture
            base=dict(tti=record.tti_index,cell=cell)
            if arch=='W':
                legal=actor.valid_groups(obs);logits=actor.logits(obs).masked_fill(~legal,-torch.inf)
                probs=logits.softmax(-1);best=logits[:,1:].max(-1).values
                rows.append(dict(**base,kind='group',action=logits.argmax(-1).tolist(),
                    empty_probability=probs[:,0].tolist(),legal_group_count=legal.sum(-1).tolist(),
                    empty_minus_best_nonempty=[float(a-b) if torch.isfinite(b) else None for a,b in zip(logits[:,0],best)],
                    prior_step=int(actor.collected_world_ttis)))
                continue
            if arch=='T':
                full=replace(s.full_public,**{f.name:getattr(s.full_public,f.name).to(device)
                    for f in fields(s.full_public) if isinstance(getattr(s.full_public,f.name),torch.Tensor)})
                logits,cache=actor.selector.encode_and_score(full)
                eligible=(full.ue_valid & full.eligible).clone()
                if s.forced_retry_ues:eligible[list(s.forced_retry_ues)]=False
                k=s.native_trace.subset.k
                subset=subset_sample(logits,eligible,k,greedy=True)
                rows.append(dict(**base,kind='subset',action=torch.where(subset.chosen)[0].tolist(),
                    inclusion_probability=subset_marginals(logits,eligible,k).tolist(),logp=float(subset.logp)))
                ix=torch.tensor([max(0,u) for u in obs.candidate_ids],device=device)
                cache=(cache[0][ix]*obs.ue_valid[:,None],cache[1],cache[2]);allocator=actor.allocator
                actions=s.native_trace.allocation_trace.actions.to(device)
                legal_history=s.native_trace.allocation_trace.legal_masks.to(device)
            else:
                cache=actor.encoder(obs);allocator=actor;actions=s.native_trace.actions.to(device)
                legal_history=s.native_trace.legal_masks.to(device)
            used=torch.zeros(18,10,dtype=torch.bool,device=device);stopped=torch.zeros(18,dtype=torch.bool,device=device)
            for j in range(8):
                # Probe the exact recorded prefix, whose native mask is immutable.
                legal=legal_history[j]
                logits=allocator.decoder(obs,cache,used,j).masked_fill(~legal,-torch.inf)
                probs=logits.softmax(-1);best=logits[:,1:].max(-1).values
                rows.append(dict(**base,kind='stage',stage=j,action=logits.argmax(-1).tolist(),
                    chosen=actions[j].tolist(),legal_ue_count=legal[:,1:].sum(-1).tolist(),
                    stop_probability=probs[:,0].tolist(),stop_logit=logits[:,0].tolist(),
                    stop_minus_best_ue=[float(a-b) if torch.isfinite(b) else None for a,b in zip(logits[:,0],best)]))
                chosen=actions[j];used=used|torch.zeros_like(used).scatter(1,(chosen-1).clamp_min(0)[:,None],(chosen>0)[:,None])
                stopped=stopped|(chosen==0)
    return rows


def stop_gradient_alignment(actor,snapshot):
    """Teacher stage gradients on the shared STOP vector, not inferred from S."""
    if snapshot.architecture not in ('R','T'):return None
    native=snapshot.replay(actor)
    trace=native.allocation_trace if snapshot.architecture=='T' else native
    decoder=actor.allocator.decoder if snapshot.architecture=='T' else actor.decoder
    gradients=[];counts=[]
    for j in range(8):
        count=int(trace.legal_masks[j,:,1:].any(-1).sum());counts.append(count)
        grad=torch.autograd.grad(-trace.stage_logp[j]/max(1,count),decoder.stop,retain_graph=True)[0]
        gradients.append(grad.detach())
    g=torch.stack(gradients);norm=g.norm(dim=1)
    return dict(genuine_heads=counts,stop_gradient_norm=norm.tolist(),
        stage0_cosine=[float(torch.dot(g[0],g[j])/(norm[0]*norm[j])) if norm[0]*norm[j]>0 else None for j in range(8)])
