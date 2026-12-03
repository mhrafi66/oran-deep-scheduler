"""Native on-policy minibatches: fixed reference, true world-time advantages, no learner substitution."""
import copy
from dataclasses import asdict,replace
from types import SimpleNamespace
import torch
from .native_window import frozen_targets
from .native_schedule import world_batches
from .prefix_training import ordered_prefixes,FrozenPrefixBatch,fit_prefix_values,prefix_ppo_epochs
from .w_physical_vmpo import WPhysicalActorBatch
from .w_adaptive_vmpo import w_adaptive_vmpo_step


def update_window(learner,window,duals,dual_version):
    arch=learner.architecture
    if arch=='S':raise ValueError('S uses MPO transition collection and replay')
    reference=copy.deepcopy(learner.actor).eval().requires_grad_(False)
    if arch=='P':
        from .p_fit import fit_p
        result=fit_p(learner,None,window.frames,duals,reference,window.labels,None,dual_version,window=window)
    else:
        result=fit_on_policy(learner,reference,window,duals,dual_version)
    learner.version+=1
    learner.world_ttis+=len(window.records)
    return result


def fit_on_policy(learner,reference,w,duals,version):
    arch=learner.architecture
    critic=learner.critic
    device=next(critic.parameters()).device
    v,y=frozen_targets(w,critic,arch,learner.config['gae_lambda'])
    advantages={}
    if arch!='W':
        with torch.no_grad():
            for i,record in enumerate(w.records):
                for ex in ordered_prefixes(record):
                    delta=y[i]-critic(w.frames[i].to(device),ex.prefix.to(device)).double().cpu()
                    advantages[i,ex.cell,ex.component]=float((delta[:,0]-(duals*delta[:,1:]).sum(-1)).mean())
        scale=float(torch.tensor(list(advantages.values()),dtype=torch.float64).std(unbiased=False)) if advantages else 0.
    else:
        delta=y-v
        scalar=(delta[:,:,0]-(delta[:,:,1:]*duals).sum(-1)).mean(-1)
    actor_steps=[]
    value_steps=[]
    stopped=False
    for epoch in range(4):
        for ids in world_batches(len(w.frames),32,learner.replay_generator):
            frames=[w.frames[i] for i in ids]
            records=[replace(w.records[i],tti_index=j) for j,i in enumerate(ids)]
            trajectory=SimpleNamespace(records=records)
            if arch=='W':
                genuine=[i for i in ids if any(bool(s.genuine.any()) for s in w.records[i].actors.values())]
                if len(genuine)>=2 and not stopped:
                    batch=WPhysicalActorBatch(w,tuple(genuine),scalar[genuine],duals,version,len(ids),
                        'frozen-physical-window',float(sum(w.records[i].feedback[:,0].sum() for i in ids)))
                    step=w_adaptive_vmpo_step(actor=learner.actor,reference=reference,
                        actor_optimizer=learner.optimizers['actor'],prices=learner.prices,
                        eta_optimizer=learner.optimizers['eta'],alpha_optimizer=learner.optimizers['alpha'],batch=batch)
                    actor_steps.append(asdict(step))
                    stopped=not step.accepted
                opt=learner.optimizers['critic']
                opt.zero_grad(set_to_none=True)
                total=0.
                for i in ids:
                    f=w.frames[i].to(device)
                    pred=critic(f)
                    loss=critic.loss(pred*1024,y[i].to(pred)*1024,f)/len(ids)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite W value loss')
                    loss.backward()
                    total+=float(loss.detach())
                torch.nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                value_steps.append(dict(loss=total))
            else:
                examples=tuple(ex for r in records for ex in ordered_prefixes(r))
                adv={(e.tti,e.cell,e.component):advantages[ids[e.tti],e.cell,e.component] for e in examples}
                batch=FrozenPrefixBatch(trajectory,frames,examples,y[ids],adv,scale,v[ids])
                if examples and scale>1e-12 and not stopped:
                    steps=prefix_ppo_epochs(learner.actor,reference,learner.optimizers['actor'],batch,
                        epochs=1,entropy_coefficient=.001*max(0.,1-learner.world_ttis/200000))
                    actor_steps.extend(steps)
                    stopped=any(not s['accepted'] for s in steps)
                value_steps.extend(fit_prefix_values(critic,learner.optimizers['critic'],batch,epochs=1))
    return dict(actor=actor_steps,critic=value_steps,worlds=len(w.records),terminal_count=sum(r.terminated for r in w.records))
