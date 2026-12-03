"""Closed physical cohorts with typed origins and audit-only PHY measurements."""
from dataclasses import asdict
import torch
from .curriculum import CohortData
from .teacher import teacher_actions as _reference_teacher_actions


def select_teacher_impl(name=None):
    """MU PF teacher implementation: 'reference' (default, rwt/teacher.py), or the exact accelerated
    'fast' (eager) / 'graph' (CUDA graphs) paths of rwt/teacher_fast.py (bitwise-identical labels; opt-in)."""
    name = name or 'reference'
    if name == 'reference':
        return _reference_teacher_actions
    if name in ('fast', 'graph'):
        from .teacher_fast import teacher_actions_fast, teacher_actions_graph
        return teacher_actions_fast if name == 'fast' else teacher_actions_graph
    raise ValueError(f'Unknown RWT teacher implementation {name!r}')


import os as _os
teacher_actions = select_teacher_impl(_os.environ.get('ORAN_RWT_TEACHER_IMPL'))
from ..temporal_collection import TemporalWorld
from ..physical_trajectory import PortfolioPhysicalTrajectoryCollector
from ..network_models import capture_public_frame
from ..physical_returns import completed_cohort_targets, assert_original_packet_reward_reconciles
from oran_scheduler.utils.event_rng import event_seed
from oran_scheduler.utils.repro_trace import digest


class Measurements:
    def __init__(self):
        self.grants=[];self.feedback=[];self.actions=[];self.decisions=[]
        self.group_counts=[0]*9;self.available_bands=0;self.available_used=0
        self.stage_genuine=[0]*8;self.stage_stop=[0]*8
        self.teacher_evaluations=0;self.scheduled_tb=0;self.scheduled_payload=0

    def decoded(self,c,plan,outcome,links,retries):
        retry_ids={r.ue_index for r in retries}
        for candidate,link in links.items():
            physical=plan.candidate_ues[candidate]
            bands=[(b,a) for b,a in zip(plan.bands,outcome.band_sinrs) if candidate in b.candidate_positions]
            pred=[];actual=[]
            for b,a in bands:
                pos=b.candidate_positions.index(candidate);mask=b.layer_ue_position==pos
                pred.append(b.predicted_sinr[...,mask].flatten());actual.append(a[...,mask].flatten())
            self.grants.append(dict(cell=c,tti=plan.decision_tti,physical_ue=physical,
                candidate=candidate,mcs=link.mcs_index,tbler=link.tbler,layers=link.num_layers,
                bands=list(link.assigned_rbgs),predicted_mean_sinr=float(torch.cat(pred).mean()),
                group_depths=[len(b.candidate_positions) for b,_ in bands],
                realized_mean_sinr=float(torch.cat(actual).mean())))

    def record(self,world,tr,decisions,snapshots,pf_sets):
        slots=[]
        for c in range(world.p.active_cells):
            dec=decisions[c];matrix=dec.allocation.candidate_by_user_slot.detach().cpu()
            groups=[]
            for m in range(18):
                group=sorted(dec.queue_ue_by_candidate[u] for u in matrix[:,m].tolist() if u>=0)
                groups.append(group);self.group_counts[len(group)]+=1
                if bool(tr.cells[c].state.tensors.rbg[m,2]>.5):
                    self.available_bands+=1;self.available_used+=int(bool(group))
            slots.append(dict(cell=c,groups=groups))
            self.scheduled_tb+=tr.cells[c].scheduled.scheduled_tb_count
            self.scheduled_payload+=tr.cells[c].scheduled.scheduled_original_payload_bytes
            # next_state is None at final closure. Arrived feedback is public;
            # all final packet events are separately reconciled from ledger.
            nxt=tr.cells[c].next_state
            if nxt is not None:
                for f in nxt.packets.arrived_feedback:self.feedback.append(asdict(f))
            snap=snapshots.get(c)
            if snap is None:continue
            trace=snap.native_trace
            if snap.architecture=='T':
                selected=set(trace.selected_ids); pf=set(pf_sets[c]);eligible=set(torch.where(snap.full_public.eligible)[0].tolist())
                self.decisions.append(dict(tti=tr.physical_tti,cell=c,kind='subset',selected=sorted(selected),
                    pf_selected=sorted(pf),overlap=len(selected&pf),selected_outside_pf=sorted(selected-pf),
                    excluded_eligible=sorted(eligible-selected),eligible_count=len(eligible),
                    subset_logp=float(trace.subset.logp),genuine=bool(snap.genuine[0])))
                trace=trace.allocation_trace
            if snap.architecture in ('R','T'):
                genuine=trace.legal_masks[...,1:].any(-1)
                for j in range(8):
                    n=int(genuine[j].sum());stop=int(((trace.actions[j]==0)&genuine[j]).sum())
                    self.stage_genuine[j]+=n;self.stage_stop[j]+=stop
                self.decisions.append(dict(tti=tr.physical_tti,cell=c,kind='allocation',
                    actions=trace.actions.tolist(),genuine_heads=genuine.tolist(),
                    stage_logp=trace.stage_logp.tolist()))
            else:
                self.decisions.append(dict(tti=tr.physical_tti,cell=c,kind='whole_group',
                    actions=trace.actions.tolist(),genuine_heads=snap.genuine.tolist(),
                    group_sizes=matrix.ge(0).sum(0).tolist(),logp=float(trace.logp)))
        self.actions.append(dict(tti=tr.physical_tti,cells=slots))


@torch.no_grad()
def collect(arch,actor,protocol,*,seed,layout_seed,prices,device,origin='actor_on_policy_rollout_data',
            greedy=False,teacher=None,keep_frames=True,pf_shortlist=False):
    if origin not in ('actor_on_policy_rollout_data','teacher_demonstration_data','evaluation'):
        raise ValueError('Unknown collection origin')
    if (origin=='teacher_demonstration_data') != (teacher is not None) and origin!='evaluation':
        raise ValueError('Teacher/source identity mismatch')
    if pf_shortlist and (arch!='T' or origin!='evaluation' or teacher is not None):
        raise ValueError('PF shortlist is an isolated T evaluation control')
    world=TemporalWorld(protocol,layout_seed=layout_seed,cohort_seed=seed,prices=prices,version=0,device=device,
                        channel_seed=event_seed(seed,'rwt-fading')%(2**31-1))
    from .cir_cache import install as _install_cir_cache
    _install_cir_cache(world)   # opt-in ORAN_RT_CIR_CACHE; default (unset) leaves the original 12-entry cache
    measure=Measurements();world.net.post_decode_observer=measure.decoded
    collector=PortfolioPhysicalTrajectoryCollector(arch);frames=[]
    for t in range(protocol.total):
        if keep_frames:frames.append(capture_public_frame(world.net.states))
        pf={}
        from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
        for c in range(protocol.active_cells):
            state,_,ranking=world.policy_inputs(c);pf[c]=shortlist_with_required_retries(state,ranking)
        forced=None
        if teacher is not None:
            forced,stats=teacher_actions(world,arch,mu=teacher=='MU-PF')
            measure.teacher_evaluations+=stats['reported_group_evaluations']
        elif pf_shortlist:
            forced,_=teacher_actions(world,arch,shortlist_only=True)
        tr,decisions,snaps=world.policy_step(arch,actor,greedy=greedy,forced_actions=forced)
        if tr.physical_tti!=t or tr.terminated!=(t+1==protocol.total):raise RuntimeError('Physical clock mismatch')
        collector.append(tr,actors=snaps);measure.record(world,tr,decisions,snaps,pf)
    trajectory=collector.freeze()
    closed=[world.net.cells[c].world.closed for c in range(21)]
    totals={key:sum(getattr(x,key) for x in closed) for key in ('offered_bytes','timely_bytes','failed_bytes','original_packet_count')}
    if totals['offered_bytes']!=totals['timely_bytes']+totals['failed_bytes']:raise ValueError('Unresolved original demand')
    raw=completed_cohort_targets(trajectory,prices)
    expected=torch.tensor([(x.reward,*x.costs) for x in closed],dtype=torch.float64)
    if not torch.allclose(raw.cohort_components,expected,atol=1e-10,rtol=1e-9):raise ValueError('44-component closure mismatch')
    assert_original_packet_reward_reconciles(raw,totals['timely_bytes'])
    packet_rows=[]
    public_totals=[world.net.cells[c].world.packet_world.totals() for c in range(21)]
    # Closure drops next_state. Fail closed if an unobserved final-boundary ACK
    # or NACK were omitted, rather than silently reporting incomplete link counts.
    if (sum(x['acks'] for x in public_totals)!=sum(f['ack'] for f in measure.feedback)
        or sum(x['nacks'] for x in public_totals)!=sum(not f['ack'] for f in measure.feedback)):
        raise RuntimeError('Feedback diagnostics omitted a public boundary')
    if any(x['pending_harq'] or x['unresolved_original_bytes'] for x in public_totals):
        raise RuntimeError('Finite episode did not fully drain')
    for c in range(21):
        # Publicly confirmed ledger API; no private decode flags.
        for row in world.net.cells[c].world.packet_world.records():
            packet_rows.append(dict(cell=c,**asdict(row)))
    totals.update(timely_packets=sum(r['timely_completion_ack_tti'] is not None for r in packet_rows),
        failed_packets=sum(r['failed_original_tti'] is not None for r in packet_rows),
        physical_ttis=protocol.total,origin=origin,teacher=teacher,seed=seed,
        timely_fraction=totals['timely_bytes']/totals['offered_bytes'] if totals['offered_bytes'] else None,
        all_cell_costs=[list(x.costs) for x in closed],closed_cells=[asdict(x) for x in closed],
        allocation_sha256=digest(measure.actions),group_depth_histogram=measure.group_counts,
        empty_rbg_fraction=measure.group_counts[0]/sum(measure.group_counts),
        new_data_rbg_utilization=measure.available_used/measure.available_bands if measure.available_bands else None,
        scheduled_transport_blocks=measure.scheduled_tb,attempted_payload_bytes=measure.scheduled_payload,
        stage_genuine=measure.stage_genuine,stage_stops=measure.stage_stop,
        reported_group_evaluations=measure.teacher_evaluations,
        first_attempt_acks=sum(f['ack'] and f['attempt']==1 for f in measure.feedback),
        first_attempt_nacks=sum(not f['ack'] and f['attempt']==1 for f in measure.feedback),
        retry_acks=sum(f['ack'] and f['attempt']>1 for f in measure.feedback),
        retry_nacks=sum(not f['ack'] and f['attempt']>1 for f in measure.feedback),
        confirmed_range_bytes=sum(r['end']-r['start'] for f in measure.feedback if f['ack'] for r in f['ranges']),
        actions=measure.actions,decisions=measure.decisions,grants=measure.grants,feedback=measure.feedback,
        original_packets=packet_rows)
    totals['public_packet_totals']=public_totals
    totals['deadline_expired_originals']=sum(r['failed_original_tti'] is not None and
        r['offer']['deadline_tti'] is not None and r['failed_original_tti']>=r['offer']['deadline_tti'] for r in packet_rows)
    totals['excluded_ue_outcomes']=[dict(cell=c,ue=u,offered=closed[c].offered_by_ue[u],
        timely=closed[c].timely_by_ue[u],signed_cost=closed[c].costs[u]) for c,u in sorted({
            (d['cell'],u) for d in measure.decisions if d['kind']=='subset' for u in d['excluded_eligible']})]
    return CohortData(trajectory,tuple(frames),origin,totals)
