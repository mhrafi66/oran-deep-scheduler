import copy
from pathlib import Path
import pytest
import torch
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.rl.portfolio.p_scenario import PublicTape,PhysicalScenarioBackend
from oran_scheduler.rl.portfolio.p_sequential_filter import SequentialFilter
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.simulator.temporal_snapshot import save_block,load_block
from oran_scheduler.utils.physical_rng import bootstrap,capture_rng
from oran_scheduler.utils.repro_trace import digest
from oran_scheduler.utils.event_rng import event_seed


@torch.no_grad()
def test_pending_ack_snapshot_and_arrived_likelihood(tmp_path):
    dev='cpu'
    bootstrap(42,'P')
    p=TemporalProtocol(active_cells=1,users=2,injection=4,deadline=6,ack_delay=2,report_age=1,
                       report_period=2,arrival_probability=1.)
    prices=torch.zeros(21,43,dtype=torch.float64)
    def make(seed=700):
        return TemporalWorld(p,layout_seed=108,cohort_seed=seed,prices=prices,version=0,device=dev)
    w=make()
    tape=PublicTape(p.arrivals(w.seed,0))
    w.policy_step('PF',None,greedy=True,record=False,recorder=tape)
    before=tape.at_root()
    pending=w.net.cells[0].world.packet_world._pending
    assert pending and not before.feedback
    f=tmp_path/'state'
    save_block(f,w,'source-A',{'counter':1})
    def step(world,tape=None):
        tr,dec,_=world.policy_step('PF',None,greedy=True,record=False,recorder=tape)
        return digest((dec,[r.next_state for r in tr.cells.values()],[r.reward_and_costs for r in tr.cells.values()],capture_rng()))
    reference=step(w,tape)
    assert tape.feedback and not before.feedback and 2 not in before.reports
    restored=make()
    with pytest.raises(ValueError,match='mismatch'):load_block(f,restored,'source-B')
    with pytest.raises(ValueError,match='mismatch'):load_block(f,make(701),'source-A')
    assert load_block(f,restored,'source-A')=={'counter':1}
    assert step(restored)==reference
    raw=bytearray(f.read_bytes())
    raw[-3]^=8
    f.write_bytes(raw)
    with pytest.raises(ValueError,match='checksum'):load_block(f,restored,'source-A')
    backend=PhysicalScenarioBackend(p,dev,prices)
    filt=SequentialFilter(backend,73,tape)
    particle=int(filt.weights.ids[0])
    scenario=filt.scenarios[particle]
    _,ll=backend._reconstruct(tape,particle,scenario)
    by_due=[e for e in tape.feedback.values() if e.due_tti==2]
    assert by_due
    inc=filt.ack_increment(tape,filt.radio(particle),particle,by_due)
    assert inc==pytest.approx(ll[2],abs=1e-14)
    # Same observations at root. Flipping a live pending private bit cannot alter them.
    hidden=next(iter(w.net.cells[0].world.packet_world._pending.values()),None)
    if hidden is not None:hidden.decoded_private=not hidden.decoded_private
    assert len(before.slots)==1 and before.root_packets[0].arrived_feedback==()


@torch.no_grad()
def test_pending_private_outcomes_do_not_change_continuation_before_due(tmp_path):
    from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
    from oran_scheduler.rl.phase6_r_actor import from_phase4
    from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
    bootstrap(532,'P')
    p=TemporalProtocol(active_cells=1,users=3,injection=3,deadline=8,ack_delay=3,report_age=1)
    def world():
        return TemporalWorld(p,layout_seed=811,cohort_seed=901,prices=torch.zeros(21,43),
            version=0,device='cpu')
    student=PCausalStudent().eval()
    a=world()
    a.policy_step('PF',None,greedy=True,record=False)
    save_block(tmp_path/'paired',a,'one',{})
    b=world()
    load_block(tmp_path/'paired',b,'one')
    pend=b.net.cells[0].world.packet_world._pending
    assert pend
    u=next(iter(pend))
    pend[u].decoded_private=not pend[u].decoded_private
    for _ in range(2):
        traces=[]
        for w in (a,b):
            state,_,rank=w.policy_inputs(0)
            obs=from_phase4(state.tensors,shortlist_with_required_retries(state,rank))
            sample=student(obs,generator=torch.Generator().manual_seed(801))
            traces.append(digest((obs,sample.actions,sample.logp,sample.legal_masks)))
            w.policy_step('PF',None,greedy=True,record=False)
        assert traces[0]==traces[1]
    replies=[{e.ue:e.ack for e in w.net.states[0].packets.arrived_feedback if e.sent_tti==0} for w in (a,b)]
    assert replies[0][u]!=replies[1][u]


@torch.no_grad()
def test_fixed_ue_geometry_with_independently_sampled_physical_episode():
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    bootstrap(33,'P')
    p=TemporalProtocol(active_cells=1,users=1,injection=1,deadline=1,ack_delay=1,report_age=0)
    a=TemporalRadio(p,25,'cpu',channel_seed=903)
    b=TemporalRadio(p,25,'cpu',channel_seed=904)
    c=TemporalRadio(p,25,'cpu',channel_seed=903)
    freq=a.runtime.frequencies[:1]
    ha=a.frequency(0,0,freq)
    for name in ("ut_loc","bs_loc","ut_orientations","bs_orientations","ut_velocities",
                 "in_state","los","bs_virtual_loc"):
        assert digest(getattr(a.top,name))==digest(getattr(b.top,name))
    assert not torch.equal(ha,b.frequency(0,0,freq))
    assert torch.equal(ha,c.frequency(0,0,freq))


@torch.no_grad()
def test_future_report_innovations_are_independent_given_one_particle():
    from oran_scheduler.rl.portfolio.p_scenario import PublicTape,PhysicalScenarioBackend
    from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    bootstrap(125,'P')
    p=TemporalProtocol(active_cells=1,users=2,injection=2,deadline=3,ack_delay=2,
                       report_age=0,report_period=2,missing=0.)
    lam=torch.zeros(21,43)
    live=TemporalWorld(p,layout_seed=27,cohort_seed=125,prices=lam,version=0,device='cpu')
    tape=PublicTape(p.arrivals(125,0))
    tape.capture_start(live)
    b=PhysicalScenarioBackend(p,'cpu',lam)
    def draws(scenario):
        w,_=b._reconstruct(tape,99,scenario)
        assert w.radio.report is tape.reports[0][1]
        w.radio.publish(1)
        assert w.radio.report is tape.reports[0][1]
        freq=w.radio.frequency(0,2,w.radio.runtime.frequencies[:1])
        w.radio.publish(2)
        return digest(freq),digest(w.radio.report.precoder_directions),w.radio.report_seed
    left,right=draws(501),draws(507)
    assert left==draws(501) and left[0]==right[0]
    assert left[1]!=right[1] and left[2]!=right[2]
