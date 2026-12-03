"""S.14 causal demonstrations; teacher experience never enters MPO replay."""
import copy
import torch
from .p_candidates import canonical_actions
from .temporal_collection import TemporalWorld
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.event_rng import event_seed


def demonstrate(obs,setting,*,stable_ids=None):
    # Cycle single-user PF, EDF and debt, plus a two-user direction-diversity rule.
    groups=[set() for _ in range(18)]
    users=torch.where(obs.ue_valid & obs.eligible)[0].tolist()
    for r in range(18):
        if obs.rbg[r,2]<=.5:continue
        def score(u):
            rate=float(obs.edge[u,r,0]) if obs.edge_valid[u,r] else .1/8
            pf=rate/(1e-3+float(obs.ue[u,4]))
            return (pf,-float(obs.ue[u,14]),float(obs.ue[u,7]),
                    pf/(1+sum(float(obs.pair[r,u,v,0]) for v in groups[r])))[setting]
        for _ in range(2 if setting==3 else 1):
            choices=[u for u in users if u not in groups[r]]
            if choices:groups[r].add(max(choices,key=lambda u:(score(u),-u)))
    return canonical_actions(groups,obs.ue.device,stable_ids)


def s_reported_pf_demo(obs, state, rates, history):
    """Encode the actual public SU-PF allocation, leaving reserved HARQ to the bridge."""
    from oran_scheduler.rl.phase6_r_reported_pf import reported_su_pf_allocation
    eligible=torch.zeros(len(rates),dtype=torch.bool,device=rates.device)
    positions={u:i for i,u in enumerate(obs.candidate_ids) if u>=0}
    for u,i in positions.items():
        eligible[u]=obs.eligible[i]
    matrix=reported_su_pf_allocation(public=state.packets,eligible=eligible,
        reported_scores=rates,retry_reservations=state.retry_reservations,history=history)
    groups=[set() for _ in range(18)]
    for band,u in enumerate(matrix[0].tolist()):
        if u>=0 and obs.rbg[band,2]>.5:
            groups[band].add(positions[u])
    return canonical_actions(groups,obs.ue.device)


def warm_start(learner,prices):
    arch=learner.architecture
    p=TemporalProtocol(**learner.config['temporal'])
    count=2048 if learner.config['mode']=='full-scale' else p.total
    device=next(learner.actor.parameters()).device
    data=[];tally=0;cohort=0
    with torch.no_grad():
        while tally<count:
            seed=event_seed(learner.config['seed'],f'{arch}-classical-demonstrations',cohort)%(2**31-1)
            world=TemporalWorld(p,layout_seed=seed,cohort_seed=seed,prices=prices,version=0,device=device)
            for t in range(min(p.total,count-tally)):
                forced={}
                for c in range(p.active_cells):
                    state,rates,ids=world.policy_inputs(c)
                    obs=from_phase4(state.tensors,shortlist_with_required_retries(state,ids)).to(device)
                    setting=(t+c+cohort)%4
                    if arch=='S' and setting==0:
                        acts=s_reported_pf_demo(obs,state,rates,world.pf[c])
                    else:
                        acts=demonstrate(obs,setting,stable_ids=obs.candidate_ids if arch=="P" else None)
                    if obs.eligible.any() and (obs.rbg[:,2]>.5).any():
                        data.append((obs.to('cpu'),acts.cpu()))
                    forced[c]=acts
                world.policy_step(arch,learner.actor,greedy=False,record=False,forced_actions=forced)
                tally+=1
            cohort+=1
    if not data:raise ValueError('S demonstrations have no legal choices')
    opt=learner.mpo.actor_optimizer if arch=='S' else learner.optimizers['actor']
    for _ in range(2):
        for offset in range(0,len(data),32):
            batch=data[offset:offset+32]
            opt.zero_grad(set_to_none=True)
            for obs,a in batch:
                loss=-learner.actor(obs.to(device),actions=a.to(device)).logp/len(batch)
                if not torch.isfinite(loss):raise ValueError('Nonfinite S demonstration CE')
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(learner.actor.parameters(),1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite S demonstration gradient')
            opt.step()
    learner.teacher_initial={k:v.detach().cpu().clone() for k,v in learner.actor.state_dict().items()}
    return dict(world_ttis=tally,nonempty_cell_traces=len(data),passes=2)
