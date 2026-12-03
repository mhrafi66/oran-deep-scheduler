"""Native R/X/T prefix PPO with full joint-prefix baselines and physical GAE.

This is an explicit cell-major zero-time construction process. No physical
reward, gamma, or lambda is applied between native construction choices.
Frozen G_t is shared across internal value targets; G_t - V(z_j) differs.
"""
from dataclasses import dataclass
import copy
import math
import torch
from .network_models import ConstructionPrefix
from .physical_returns import completed_cohort_targets, physical_boundary_gae
from .t_subset import subset_entropy


@dataclass(frozen=True)
class PrefixExample:
    tti: int
    cell: int
    component: int
    prefix: ConstructionPrefix


def x_position(component):
    if component<8:
        return torch.tensor([(component//2)/4,0.,float(component%2==0),float(component%2==1)])
    return torch.tensor([(component-8)/8,1.,0.,0.])


def initial_prefix(record):
    prefix=ConstructionPrefix.empty()
    for cid,snap in record.actors.items():
        if snap.architecture!='T':
            prefix.selected[cid,list(u for u in snap.observation.candidate_ids if u>=0)]=True
    if record.actors:
        first=min(record.actors)
        if record.actors[first].architecture=='X':
            prefix.position[first]=x_position(0)
    return prefix


def ordered_prefixes(record):
    """Yield predecision states, then apply precisely that recorded action."""
    prefix=initial_prefix(record)
    for cid,snap in sorted(record.actors.items()):
        arch=snap.architecture
        if arch not in ('R','X','T'):
            raise ValueError('Prefix PPO must not replace MPO/V-MPO/Expert Iteration')
        trace=snap.native_trace
        count=len(snap.old_components)
        ids=snap.observation.candidate_ids
        for j in range(count):
            is_goal=arch=='X' and j<8 and j%2==0
            is_bundle=arch=='X' and j<8 and j%2==1
            prefix.position[cid]=(x_position(j) if arch=='X' else
                                  torch.tensor([j/count,arch=='T' and j==0,is_goal,is_bundle]))
            # Before the subset decision no selected identities are exposed.
            if bool(snap.genuine[j]):
                yield PrefixExample(record.tti_index,cid,j,prefix.clone())
            if arch=='T' and j==0:
                prefix.selected[cid,list(trace.selected_ids)]=True
                continue
            if is_goal:
                goal=int(trace.goal_actions[j//2])
                prefix.goal_depth[cid].zero_()
                if goal:
                    u=ids[(goal-1)//4]
                    prefix.goal_depth[cid,u]=((goal-1)%4+1)/4
                continue
            if is_bundle:
                goal=int(trace.goal_actions[j//2]); choice=int(trace.bundle_actions[j//2])
                if goal:
                    u=ids[(goal-1)//4]
                    prefix.targeted[cid,u]=True
                    if choice>0:
                        prefix.incidence[cid,list(trace.proposals[j//2][choice-1]),u]=True
                prefix.goal_depth[cid].zero_()
                continue
            actions=(trace.allocation_trace.actions[j-1] if arch=='T' else
                     trace.actions[j-8] if arch=='X' else trace.actions[j])
            for m,a in enumerate(actions.tolist()):
                if a==0:
                    prefix.stopped[cid,m]=True
                else:
                    u=ids[a-1]
                    if u<0 or prefix.incidence[cid,m,u] or prefix.stopped[cid,m]:
                        raise ValueError('Illegal native prefix transition')
                    prefix.incidence[cid,m,u]=True
            prefix.stopped[cid] |= prefix.incidence[cid].sum(-1)>=8
        prefix.position[cid]=torch.tensor([1.,0.,0.,0.])


def replay_components(actor,snapshot):
    live=snapshot.replay(actor)
    if snapshot.architecture=='R':
        return live.stage_logp,live.stage_entropy
    if snapshot.architecture=='X':
        return live.component_logps,live.component_entropies
    if snapshot.architecture=='T':
        full=snapshot.full_public
        device=next(actor.parameters()).device
        from .physical_trajectory import _tree_copy
        full=_tree_copy(full,device)
        eligible=(full.ue_valid&full.eligible).clone()
        if snapshot.forced_retry_ues: eligible[list(snapshot.forced_retry_ues)]=False
        entropy=subset_entropy(actor.selector(full),eligible,live.subset.k)
        return (torch.cat((live.subset.logp[None],live.allocation_trace.stage_logp)),
                torch.cat((entropy[None],live.allocation_trace.stage_entropy)))
    raise ValueError('Only R/X/T may use prefix PPO')


@dataclass
class FrozenPrefixBatch:
    trajectory: object
    frames: tuple
    examples: tuple
    targets: torch.Tensor
    advantages: dict
    advantage_scale: float
    initial_values: torch.Tensor


@torch.no_grad()
def freeze_prefix_batch(trajectory,frames,critic,duals,*,trace_lambda=.95):
    if trajectory.architecture not in ('R','X','T') or len(frames)!=len(trajectory.records):
        raise ValueError('Native complete R/X/T cohort and all public frames required')
    device=next(critic.parameters()).device
    starts=torch.stack([critic(f.to(device),initial_prefix(r).to(device)).cpu().double()
                        for f,r in zip(frames,trajectory.records)])
    raw=completed_cohort_targets(trajectory,duals)
    gae=physical_boundary_gae(raw,torch.cat((starts,torch.zeros(1,21,44,dtype=torch.float64))),
                              trace_lambda=trace_lambda)
    examples=tuple(e for r in trajectory.records for e in ordered_prefixes(r))
    advantages={}
    for e in examples:
        value=critic(frames[e.tti].to(device),e.prefix.to(device)).cpu().double()
        delta=gae.component_value_targets[e.tti]-value
        scalar=(delta[:,0]-(delta[:,1:]*raw.duals).sum(-1)).mean()
        advantages[(e.tti,e.cell,e.component)]=float(scalar)
    vals=torch.tensor(list(advantages.values()),dtype=torch.float64)
    if vals.numel()<2 or not torch.isfinite(vals).all():
        raise ValueError('Insufficient finite native-prefix training samples')
    scale=float(vals.std(unbiased=False))
    if scale<1e-12:
        raise ValueError('No physical-return contrast; do not claim actor learning')
    return FrozenPrefixBatch(trajectory,tuple(frames),examples,gae.component_value_targets,
                              advantages,scale,starts)


def prefix_ppo_epochs(actor,reference,optimizer,batch,*,epochs=4,clip=.1,
                      entropy_coefficient=.001,max_log_ratio=.2,max_grad_norm=1.):
    if epochs not in range(1,5) or not 0<clip<1 or entropy_coefficient<0:
        raise ValueError('Invalid prefix PPO configuration')
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError('Frozen generating actor required')
    device=next(actor.parameters()).device
    entries=[(r.tti_index,c,s) for r in batch.trajectory.records for c,s in sorted(r.actors.items())]
    max_behavior_error=0.
    with torch.no_grad():
        for _,_,snap in entries:
            old,_=replay_components(reference,snap)
            max_behavior_error=max(max_behavior_error,float((old.cpu().double()-snap.old_components.double()).abs().max()))
            if not torch.allclose(old.cpu().double(),snap.old_components.double(),atol=2e-4,rtol=2e-5):
                raise ValueError('Reference does not reproduce generating likelihood')
    reports=[]
    for epoch in range(epochs):
        before=copy.deepcopy(actor.state_dict());opt_before=copy.deepcopy(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True)
        total=0.
        selector_pg = None
        for t,c,snap in entries:
            new,entropy=replay_components(actor,snap)
            old=snap.old_components.to(new)
            mask=snap.genuine.to(device)
            delta=new-old
            if not torch.isfinite(delta).all() or (bool(mask.any()) and float(delta[mask].abs().max())>max_log_ratio):
                optimizer.zero_grad(set_to_none=True)
                return reports+[dict(epoch=epoch,accepted=False,reason='pre-update trust guard')]
            a=new.new_tensor([batch.advantages.get((t,c,j),0.)/batch.advantage_scale for j in range(len(new))])
            ratio=delta.exp()
            if snap.architecture=='T' and bool(mask[0]):
                head=tuple(actor.selector.score.parameters())
                surrogate=-torch.minimum(ratio[0]*a[0],ratio[0].clamp(1-clip,1+clip)*a[0])/len(batch.frames)
                grad=torch.autograd.grad(surrogate,head,retain_graph=True)
                flat=torch.cat([g.detach().flatten() for g in grad])
                selector_pg=flat if selector_pg is None else selector_pg+flat
            loss=-(torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a)*mask).sum()
            loss=(loss-entropy_coefficient*(entropy*mask).sum())/len(batch.frames)
            if not bool(torch.isfinite(entropy).all()) or not bool(torch.isfinite(loss)):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError('Nonfinite prefix entropy/objective')
            if loss.requires_grad:
                loss.backward()
            total+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),max_grad_norm)
        if not torch.isfinite(norm) or float(norm)<=0:
            optimizer.zero_grad(set_to_none=True)
            raise ValueError('No finite actor gradient')
        optimizer.step()
        try:
            with torch.no_grad():
                if any(not bool(torch.isfinite(p).all()) for p in actor.parameters()):
                    raise FloatingPointError('Nonfinite updated policy parameter')
                drift=0.;world_kl=0.
                for _,_,snap in entries:
                    new,entropy=replay_components(actor,snap)
                    if not bool(torch.isfinite(new).all()) or not bool(torch.isfinite(entropy).all()):
                        raise FloatingPointError('Nonfinite updated native policy')
                    mask=snap.genuine.to(device)
                    if bool(mask.any()):
                        log_ratio=(new-snap.old_components.to(new))[mask]
                        # Nonnegative sampled conditional KL estimator under
                        # the unweighted generating prefix distribution.
                        world_kl+=float((log_ratio.exp()-1-log_ratio).sum())/len(batch.frames)
                        drift=max(drift,float((new-snap.old_components.to(new))[mask].abs().max()))
        except Exception:
            actor.load_state_dict(before);optimizer.load_state_dict(opt_before)
            raise
        accepted=math.isfinite(drift) and drift<=max_log_ratio and math.isfinite(world_kl) and world_kl<=.02*21
        if not accepted:
            actor.load_state_dict(before);optimizer.load_state_dict(opt_before)
        changed=sum(not torch.equal(before[k],v) for k,v in actor.state_dict().items())
        reports.append(dict(epoch=epoch,accepted=accepted,loss=total,
                            changed_parameter_tensors=changed,world_kl_estimate=world_kl,
                            gradient_norm=float(norm),max_log_ratio=drift,
                            behavior_replay_absmax=max_behavior_error,
                            selector_policy_grad_norm=(float(selector_pg.norm()) if selector_pg is not None else 0.),
                            selector_head_changed=any(k.startswith('selector.score.') and not torch.equal(v,before[k])
                                                      for k,v in actor.state_dict().items()),
                            advantage_scale=batch.advantage_scale))
        if not accepted: break
    return reports


def fit_prefix_values(critic,optimizer,batch,*,epochs=1,loss_scale=1024.):
    device=next(critic.parameters()).device
    # Physical start values also supervise silent TTIs, while genuine internal
    # states receive the same telescoped target, never another physical reward.
    rows=[(t,initial_prefix(r)) for t,r in enumerate(batch.trajectory.records)]
    rows += [(e.tti,e.prefix) for e in batch.examples]
    reports=[]
    for _ in range(epochs):
        before=copy.deepcopy(critic.state_dict())
        optimizer.zero_grad(set_to_none=True);total=0.
        for t,prefix in rows:
            frame=batch.frames[t].to(device)
            prediction=critic(frame,prefix.to(device))
            target=batch.targets[t].to(prediction)
            loss=critic.loss(prediction*loss_scale,target*loss_scale,frame)/len(rows)
            if not torch.isfinite(loss): raise ValueError('Nonfinite value loss')
            loss.backward();total+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(critic.parameters(),1.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite value gradient')
        optimizer.step()
        changed=sum(not torch.equal(before[k],v) for k,v in critic.state_dict().items())
        reports.append(dict(loss=total,gradient_norm=float(norm),changed_parameter_tensors=changed))
    return reports
