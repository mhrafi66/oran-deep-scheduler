"""State coverage, objective-version retention and balanced Expert Iteration batches."""
from .p_budget import label_root_indices
from oran_scheduler.utils.event_rng import event_seed
import torch


def capture_schedule(protocol):
    actual=min(protocol.injection,2048)
    labels=128 if actual==2048 else min(2,actual)
    return label_root_indices(actual_ttis=actual,labels=labels,
                              min_root=min(protocol.report_age,actual-labels))


def generate_iteration(roots, *, backend, reference, tail, prices, cells, version,
                       dual_version, seed, live_seed, schedule, offsets=None):
    from .p_training import plan_label
    if offsets is None:offsets=tuple(len(root.slots) for root in roots)
    if tuple(offsets)!=tuple(schedule) or len(roots)!=len(offsets):
        raise ValueError('Missing, duplicated or displaced predecision label root')
    episode=0
    for index,root in enumerate(roots):
        if index and root.reports[0] is not roots[index-1].reports[0]:episode+=1
        focal=(version*len(roots)+index)%cells
        root_seed=event_seed(seed,'teacher',version,offsets[index])
        label=plan_label(backend=backend,public_history=root,student=reference,frozen_value=tail,
            duals=prices,focal_cell=focal,root_seed=root_seed,live_seed=live_seed[index] if isinstance(live_seed,(list,tuple)) else live_seed,iteration=version,
            dual_version=dual_version,student_version=version,posterior_seed=event_seed(seed,"belief",version,episode))
        yield root,label


def balanced_batches(history,generator,batch=32):
    # Each retained iteration has equal weight even if pilot counts differ.
    n=max(map(len,history))
    picks=[]
    for group in history:
        if not group: raise ValueError('Empty retained teacher iteration')
        order=torch.randperm(len(group),generator=generator).tolist()
        picks.extend(group[order[i%len(order)]] for i in range(n))
    shuffled=torch.randperm(len(picks),generator=generator).tolist()
    for i in range(0,len(shuffled),batch):
        yield [picks[j] for j in shuffled[i:i+batch]]
