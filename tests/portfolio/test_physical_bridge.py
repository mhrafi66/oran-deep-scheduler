"""Integration tests with original Phase4WorldState and actual production bridge.

A fake reported CSI dataclass substitutes only *transmit-plan freezing*;
no Sionna, GPU, or physical-decode success is claimed.
"""
from dataclasses import dataclass, replace
import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
from oran_scheduler.rl.portfolio.physical_bridge import bridge_portfolio_action
from oran_scheduler.simulator.phase4_training_world import Phase4WorldState, PublicHARQReservation
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
from oran_scheduler.simulator import phase6_r_phy_bridge as physical
from test_phase6_r_phy_bridge import fullpool


@dataclass
class PublishedReport:
    recommended_rank: torch.Tensor


@dataclass
class MockBand:
    rbg_index: int
    physical_ues: tuple[int, ...]


@dataclass
class MockTx:
    bands: tuple[MockBand, ...]


@pytest.fixture
def fake_freezer(monkeypatch):
    calls=[]
    def freeze(**kwargs):
        calls.append(kwargs)
        mat=kwargs['allocation'].candidate_by_user_slot
        gids=kwargs['candidate_ues']
        bands=tuple(MockBand(m,tuple(int(gids[int(x)]) for x in mat[:,m] if x>=0))
                    for m in range(18) if bool((mat[:,m]>=0).any()))
        return MockTx(bands)
    monkeypatch.setattr(physical,'freeze_transmitter_from_report',freeze)
    return calls


def context(*, available=2, retry=()):
    full=fullpool(available=available, eligible=tuple(u for u in (0,2,5) if u not in {r.ue_index for r in retry}))
    for reservation in retry:
        full.rbg[list(reservation.rbgs),2]=0.
    state=Phase4WorldState(2,None,full,retry,0)
    obs=from_phase4(full,(0,2,5))
    report=PublishedReport(torch.tensor([[1,1,2,1,1,1,1,1,1,1,1,1]],dtype=torch.long))
    opts=dict(state=state,observation=obs,reported_csi=report,
              local_to_global={0:6,2:8,5:9},serving_cell_index=6,
              tx_power_w=1.,noise_power_w=.1,subcarriers_per_rbg=12)
    return opts


@pytest.mark.parametrize('name,actor_type', [('S',SConditionalActor),('W',WWholeGroupActor),('P',PCausalStudent)])
def test_allocation_physically_accepted_and_native_logprob_kept(name,actor_type,fake_freezer):
    torch.manual_seed(31)
    opts=context(available=2)
    actor=actor_type().eval()
    with torch.no_grad():
        trace=actor(opts['observation'],greedy=True)
        out=bridge_portfolio_action(architecture=name,trace=trace,**opts)
    assert out.native is trace
    assert out.acting_local_ues==(0,2,5)
    assert torch.isfinite(out.native.logp)
    assert out.physical.decision.queue_ue_by_candidate==(0,2,5)
    assert out.physical.decision.allocation.candidate_by_user_slot.shape==(8,18)
    assert (out.physical.decision.allocation.candidate_by_user_slot[:,2:]==-1).all()
    if fake_freezer:
        assert all(call['report_tti']==1 for call in fake_freezer)


def test_retry_rank_and_reserved_membership_preserved(fake_freezer):
    res=(PublicHARQReservation(2,(1,),4,1,80),)
    opts=context(available=3,retry=res)
    actor=SConditionalActor().eval()
    with torch.no_grad():
        trace=actor(opts['observation'],greedy=True)
        out=bridge_portfolio_action(architecture='S',trace=trace,**opts)
    assert out.physical.retried_local_ues==(2,)
    assert out.physical.decision.allocation.candidate_by_user_slot[0,1]==1
    if fake_freezer:
        assert int(fake_freezer[0]['reported_csi'].recommended_rank[0,8])==1


def test_missing_radio_provenance_fails_closed(fake_freezer):
    opts=context()
    with torch.no_grad():
        tr=SConditionalActor().eval()(opts['observation'],greedy=True)
    opts['state']=replace(opts['state'],tti_index=3)
    with pytest.raises(ValueError,match='Causal observation'):
        bridge_portfolio_action(architecture='S',trace=tr,**opts)


def test_native_likelihood_mismatch_fails_closed(fake_freezer):
    opts=context()
    with torch.no_grad():
        tr=SConditionalActor().eval()(opts['observation'],greedy=True)
    broken=replace(tr,logp=tr.logp+1.)
    with pytest.raises(ValueError,match='component sum'):
        bridge_portfolio_action(architecture='S',trace=broken,**opts)


def test_t_prototype_binds_exact_shortlist(fake_freezer):
    opts=context()
    full=opts['state'].tensors
    model=TTwoLevelPrototype().eval()
    with torch.no_grad():
        tr=model(full,greedy=True)
        opts['observation']=from_phase4(full,tr.selected_ids)
        out=bridge_portfolio_action(architecture='T',trace=tr,**opts)
    assert out.native is tr
    assert out.acting_local_ues==tr.selected_ids
    assert out.physical.decision.queue_ue_by_candidate==tr.selected_ids


def test_t_rejects_wrong_shortlist_and_unsupported_architecture(fake_freezer):
    opts=context()
    full=opts['state'].tensors
    with torch.no_grad():
        tr=TTwoLevelPrototype().eval()(full,greedy=True)
    opts['observation']=from_phase4(full,(0,2))
    with pytest.raises(ValueError,match='selected shortlist'):
        bridge_portfolio_action(architecture='T',trace=tr,**opts)
    with pytest.raises(TypeError,match='native complete'):
        bridge_portfolio_action(architecture='X',trace=tr,**opts)
    with pytest.raises(ValueError,match='Only S/W/X/P'):
        bridge_portfolio_action(architecture='R',trace=tr,**opts)
