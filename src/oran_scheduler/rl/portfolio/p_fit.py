"""Physical Expert Iteration update. Retain only replayable public student labels."""
import copy
import math
import torch
from .p_scenario import PhysicalScenarioBackend
from .p_training import plan_label,expert_iteration_objective
from .s_training import world_reference_kl
from .physical_returns import completed_cohort_targets,physical_boundary_gae
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.event_rng import event_seed


def fit_p(learner,trajectory,frames,duals,reference,tape,cohort_seed,dual_version,*,window=None):
    if tape is None:
        raise ValueError('P requires an actual nonterminal public decision history')
    device=next(learner.actor.parameters()).device
    version=learner.version
    from .p_iteration import capture_schedule,generate_iteration,balanced_batches
    backend=PhysicalScenarioBackend(TemporalProtocol(**learner.config['temporal']),device,duals,dual_version)
    tail=copy.deepcopy(learner.critic).eval().requires_grad_(False)
    if learner.label_version!=dual_version:
        learner.p_labels.clear()
        learner.label_version=dual_version
    schedule=capture_schedule(backend.p)
    offsets=None
    if window is not None:
        from .p_budget import label_root_indices
        count=128 if len(frames)==2048 else len(window.labels)
        schedule=label_root_indices(actual_ttis=len(frames),labels=count,min_root=min(2,len(frames)-count))
        offsets,cohort_seed,tape=zip(*window.labels)
    items=[]
    evidence=[]
    for root,label in generate_iteration(tape,backend=backend,reference=reference,tail=tail,prices=duals,
            cells=learner.config['active_cells'],version=version,dual_version=dual_version,
            seed=learner.config['seed'],live_seed=cohort_seed,schedule=schedule,offsets=offsets):
        items.append(dict(obs={c:o.to('cpu') for c,o in root.observations.items()},focal=label.focal_cell,
            actions=tuple(c.actions.cpu() for c in label.candidates),scores=label.validation_scores.cpu(),
            baseline=label.baseline_score,version=version,dual_version=dual_version,root_tti=len(root.slots)))
        evidence.append(dict(root_tti=len(root.slots),focal_cell=label.focal_cell,posterior=backend.diagnostics,
            duplicates=list(root.duplicates),finalists=[c.index for c in label.candidates],
            search_seeds=label.search_seeds,validation_seeds=label.validation_seeds,
            validation_scores=label.validation_scores.tolist(),unique_search=label.unique_search_roots,
            unique_validation=label.unique_validation_roots))
    learner.p_labels=(learner.p_labels+[items])[-4:]
    actor_steps=[]
    for epoch in range(2):
        for batch in balanced_batches(learner.p_labels,learner.replay_generator):
            actor=learner.actor
            before=copy.deepcopy(actor.state_dict());optimizer=learner.optimizers['actor']
            opt=copy.deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            contexts=[];losses=[];clipped=[];effective=[]
            for item in batch:
                obs={c:o.to(device) for c,o in item['obs'].items()}
                focus=obs[item['focal']]
                logps=torch.stack([actor(focus,actions=a.to(device)).logp for a in item['actions']])
                with torch.no_grad():
                    old={c:reference(o) for c,o in obs.items()}
                live={c:actor(o,actions=old[c].actions) for c,o in obs.items()}
                kl=world_reference_kl(old,live)
                loss,weights,clipfrac=expert_iteration_objective(logps[None],item['scores'].to(logps)[None],
                    logps.new_tensor([item['baseline']]),kl[None],alpha=learner.p_alpha)
                clipped.append(clipfrac)
                effective.append(float(weights.square().sum().reciprocal()))
                (loss/len(batch)).backward()
                contexts.append((obs,old))
                losses.append(float(loss.detach()))
            norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
            if not torch.isfinite(norm) or norm<=0:raise ValueError('Invalid P imitation gradient')
            optimizer.step()
            with torch.no_grad():
                kl=sum(float(world_reference_kl(old,{c:actor(o,actions=old[c].actions)
                         for c,o in obs.items()})) for obs,old in contexts)/len(contexts)
            accepted=math.isfinite(kl) and kl<=2*.02*21 and all(torch.isfinite(p).all() for p in actor.parameters())
            if not accepted:
                actor.load_state_dict(before);optimizer.load_state_dict(opt)
            if math.isfinite(kl):
                learner.p_alpha=max(0.,learner.p_alpha+.01*(kl-.02*21))
            actor_steps.append(dict(accepted=accepted,loss=sum(losses)/len(losses),gradient_norm=float(norm),
                kl=kl,clipped_fraction=sum(clipped)/len(clipped),effective_teacher_atoms=sum(effective)/len(effective),changed_parameter_tensors=sum(not torch.equal(before[k],v) for k,v in actor.state_dict().items())))
            if not accepted:break
        if not actor_steps[-1]["accepted"]:break
    with torch.no_grad():
        if window is not None:
            from .native_window import frozen_targets
            V,targets=frozen_targets(window,tail,'P',.95)
        else:
            V=torch.stack([tail(f.to(device)).cpu().double() for f in frames])
            targets=physical_boundary_gae(completed_cohort_targets(trajectory,duals),
                torch.cat([V,torch.zeros_like(V[:1])]),trace_lambda=.95).component_value_targets
    critic_steps=[]
    from .native_schedule import world_batches
    for _ in range(4):
        for indices in world_batches(len(frames),32,learner.replay_generator):
            before=copy.deepcopy(learner.critic.state_dict())
            opt=learner.optimizers['critic'];opt.zero_grad(set_to_none=True)
            total=0.
            for i in indices:
                f,y=frames[i],targets[i]
                frame=f.to(device);pred=learner.critic(frame)
                loss=learner.critic.loss(pred*1024,y.to(pred)*1024,frame)/len(indices)
                if not torch.isfinite(loss):raise ValueError('Nonfinite P value loss')
                loss.backward();total+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(learner.critic.parameters(),1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite P value gradient')
            opt.step()
            critic_steps.append(dict(loss=total,gradient_norm=float(norm),changed_parameter_tensors=sum(
                not torch.equal(before[k],v) for k,v in learner.critic.state_dict().items())))
    return dict(actor=actor_steps,critic=critic_steps,frozen_value_absmax=float(V.abs().max()),
       label_roots=evidence,retained_iterations=len(learner.p_labels),
       physical_history_replay_ttis=backend.replayed_history_ttis,physical_reconstructions=backend.reconstruction_calls,
       posterior_layout_builds=backend.filter.layout_calls,posterior_likelihood_evaluations=backend.filter.likelihood_calls,
       physical_scenario_evaluations=backend.scenario_evaluation_calls,scenario_decision_ttis=backend.scenario_ttis,
       confirmed_header_ttis=backend.confirmed_header_ttis,unresolved_phy_ttis=backend.unresolved_phy_ttis,
       branch_restores=backend.branch_restores,prefix_sinr_hits=backend.prefix_cache.hits,
       prefix_seconds=backend.prefix_seconds,rollout_seconds=backend.rollout_seconds)
