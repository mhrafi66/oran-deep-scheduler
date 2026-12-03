"""P.6 canonical root allocations. All scoring inputs are public."""
import random
import torch
from .s_actor import FIRST, SECOND


def canonical_actions(groups,device,stable_ids=None):
    matrix=torch.zeros(8,18,dtype=torch.long,device=device)
    for r,members in enumerate(groups):
        if members:
            ordered=sorted(members,key=stable_ids.__getitem__ if stable_ids is not None else None)
            matrix[:len(members),r]=torch.tensor([u+1 for u in ordered],device=device)
    return torch.stack([matrix[:,FIRST],matrix[:,SECOND]],dim=1)


def groups_of(trace):
    m=trace.allocation.candidate_by_user_slot.cpu()
    return [set(int(v) for v in m[:,r] if v>=0) for r in range(18)]


@torch.no_grad()
def root_candidates(obs,student,seed):
    dev=obs.ue.device
    rng=random.Random(seed)
    generator=torch.Generator(device=dev).manual_seed(seed)
    base=[]
    for _ in range(8):
        base.append((groups_of(student(obs,generator=generator)),'student'))
    eligible=torch.where(obs.eligible & obs.ue_valid)[0].tolist()
    available=(obs.rbg[:,2]>.5).tolist()
    rank=obs.ranks.tolist()
    edge=obs.edge[:,:,0].cpu()
    delivered=obs.ue[:,4].cpu()
    slack=obs.ue[:,14].cpu()
    debt=obs.ue[:,7].cpu()
    correlation=obs.pair[:,:,:,0].cpu()
    for rule in ('PF','EDF','debt','diversity','PF-EDF-.25','PF-EDF-.75','PF-debt-.25','PF-debt-.75'):
        groups=[set() for _ in range(18)]
        for r in range(18):
            if not available[r] or not eligible:
                continue
            def score(u):
                pf=float(edge[u,r] if obs.edge_valid[u,r] else .1/8)/(1e-3+float(delivered[u]))
                deadline=-float(slack[u])
                balance=float(debt[u])
                if rule=='PF':return pf
                if rule=='EDF':return deadline
                if rule=='debt':return balance
                if rule=='diversity':
                    return pf/(1+sum(float(correlation[r,u,v]) for v in groups[r]))
                w=.25 if rule.endswith('.25') else .75
                return (1-w)*pf+w*(deadline if 'EDF' in rule else balance)
            target=2 if rule=='diversity' else 1
            for _ in range(target):
                legal=[u for u in eligible if u not in groups[r] and
                       sum(rank[v] for v in groups[r])+rank[u]<=16]
                if legal:groups[r].add(max(legal,key=lambda u:(score(u),-u)))
        base.append((groups,rule))
    # Keep the generating student baseline at zero; seed the other order and
    # the single-edit choices. Reject illegal edits instead of repairing them.
    if not eligible or not any(available):
        raise ValueError('No physical root choice at this label state')
    for edit in range(16):
        made=False
        for _ in range(256):
            source,_=rng.choice(base[:16])
            groups=[set(g) for g in source]
            active=[b for b,g in enumerate(groups) if g]
            if not active:continue
            b=rng.choice(active)
            u=rng.choice(sorted(groups[b]))
            target=b
            v=u
            if edit%2:
                choices=[r for r in range(18) if available[r] and r!=b and u not in groups[r]]
                if not choices:continue
                target=rng.choice(choices)
            else:
                choices=[v for v in eligible if v not in groups[b]]
                if not choices:continue
                v=rng.choice(choices)
            groups[b].remove(u)
            groups[target].add(v)
            if len(groups[target])<=8 and sum(rank[j] for j in groups[target])<=16:
                base.append((groups,'move' if edit%2 else 'replace'))
                made=True
                break
        if not made:
            # P.6 prescribes legal single edits, not a quota of each edit type.
            # Exhaust the alternative class on sparse supports instead of
            # giving up after random rejection or inserting a non-edit atom.
            for source,_ in base[:16]:
                for band,members in enumerate(source):
                    for old in sorted(members):
                        alternatives=[(band,new) for new in eligible if new not in members]
                        alternatives.extend((r,old) for r in range(18) if r!=band and available[r] and old not in source[r])
                        rng.shuffle(alternatives)
                        for target,new in alternatives:
                            groups=[set(g) for g in source]
                            groups[band].remove(old)
                            groups[target].add(new)
                            if len(groups[target])<=8 and sum(rank[j] for j in groups[target])<=16:
                                base.append((groups,'move' if target!=band else 'replace'))
                                made=True
                                break
                        if made:break
                    if made:break
                if made:break
        if not made:raise ValueError('Scheduled root admits no legal P.6 single edit')
    tail=base[1:]
    rng.shuffle(tail)
    ordered=[base[0],*tail]
    keys=[tuple(tuple(sorted(g)) for g in groups) for groups,_ in ordered]
    return [(canonical_actions(groups,dev,obs.candidate_ids),kind) for groups,kind in ordered],tuple(keys.index(k) for k in keys)
