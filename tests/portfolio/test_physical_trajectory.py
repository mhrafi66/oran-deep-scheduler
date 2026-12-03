"""Causal portfolio evidence contracts; synthetic barriers are not PHY proof."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.rl.portfolio.physical_trajectory import (
    PortfolioPhysicalTrajectoryCollector, PortfolioRecordedDecision,
)
from oran_scheduler.rl.portfolio.world_policy import act_portfolio_world
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor, XPublicAux
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
from test_physical_bridge import context, fake_freezer
from oran_scheduler.simulator.phase4_training_world import PublicHARQReservation


def barrier(t, *, arch='S', reward=0., terminal=False, missing=None, cost_count=43):
    prefixes={'S':16,'W':1,'X':16,'P':16,'T':9}
    cells={}
    for c in range(21):
        if c == missing:
            continue
        cells[c]=SimpleNamespace(
            tti_index=t, reward=reward if c==6 else 0.,
            costs=tuple(.125 if c==6 else 0. for _ in range(cost_count)),
            terminated=terminal,
            prefix_count=prefixes[arch] if c==6 and t==2 else 0,
        )
    return SimpleNamespace(physical_tti=t,cells=cells,terminated=terminal)


def snapshot(arch, *, model=None, retry=()):
    opts=context(available=3,retry=retry)
    # This mock's recommended-RI for physical UE 8 needs to be consistent.
    opts['reported_csi'].recommended_rank[0,8]=2
    types={'S':SConditionalActor,'W':WWholeGroupActor,'X':XCompletionBundleActor,
           'P':PCausalStudent,'T':TTwoLevelPrototype}
    model = types[arch]().eval() if model is None else model
    common=dict(architecture=arch,actor=model,state=opts['state'],
                reported_csi=opts['reported_csi'],local_to_global=opts['local_to_global'],
                serving_cell_index=6,tx_power_w=1.,noise_power_w=.1,
                subcarriers_per_rbg=12,greedy=False)
    if arch=='X':
        raw=torch.zeros(10,4);raw[:3,0]=64.
        rate=torch.zeros(10,18);rate[:3,:3]=40.
        common['x_aux']=XPublicAux(raw,rate,'published:physical-trajectory-test')
    if arch!='T':
        common['shortlist']=(0,2,5)
    with torch.no_grad():
        step=act_portfolio_world(**common)
    return PortfolioRecordedDecision.capture(state=opts['state'],step=step),model,step


@pytest.mark.parametrize('arch',['S','W','X','P','T'])
def test_all_five_capture_pre_phy_and_differentiable_native_replay(arch,fake_freezer):
    torch.manual_seed(210)
    record,model,step=snapshot(arch)
    assert record.observation.tti_index==2
    assert record.old_components.numel()==(18 if arch=='W' else 9 if arch=='T' else 16)
    assert record.old_components.device.type=='cpu'
    assert record.old_logp.grad_fn is None
    assert record.native_trace.logp.grad_fn is None
    assert record.genuine.dtype==torch.bool
    assert record.x_aux is not None if arch=='X' else record.x_aux is None
    model.zero_grad(set_to_none=True)
    replay=record.replay(model)
    assert torch.allclose(replay.logp,record.old_logp,atol=1e-5)
    assert replay.logp.requires_grad
    (-replay.logp).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    col=PortfolioPhysicalTrajectoryCollector(arch)
    col.append(barrier(0))
    col.append(barrier(1))
    col.append(barrier(2,arch=arch),actors={6:record})
    col.append(barrier(3,reward=7.5,terminal=True))
    trajectory=col.freeze()
    assert trajectory.physical_feedback.shape==(4,21,44)
    assert trajectory.actor_ttis==(2,)
    assert trajectory.actor_presence[:,6].tolist()==[False,False,True,False]
    assert trajectory.physical_feedback[3,6,0].item()==7.5
    assert trajectory.terminal
    assert trajectory.records[3].actors=={}


def test_pre_phy_tensor_snapshot_survives_mutation(fake_freezer):
    record,model,step=snapshot('S')
    value=record.observation.ue[0,0].item()
    original=record.native_trace.actions.clone()
    assert not record.observation.ue.requires_grad
    assert record.observation.ue.device.type=='cpu'
    # Mutating the source trace after capture cannot corrupt saved behavior.
    step.physical_action.native.actions[0,0,0]=99
    assert torch.equal(original,record.native_trace.actions)
    assert record.observation.ue[0,0].item()==value


def test_no_early_terminal_or_partial_barrier_and_no_postterminal_append():
    col=PortfolioPhysicalTrajectoryCollector('S')
    with pytest.raises(ValueError,match='sequential'):
        col.append(barrier(1))
    with pytest.raises(ValueError,match='21-cell'):
        col.append(barrier(0,missing=20))
    with pytest.raises(ValueError,match='43-cost'):
        col.append(barrier(0,cost_count=42))
    col.append(barrier(0))
    with pytest.raises(ValueError,match='unfinished cohort'):
        col.freeze()
    assert not col.freeze(require_terminal=False).terminal
    col.append(barrier(1,terminal=True))
    with pytest.raises(ValueError,match='after terminal'):
        col.append(barrier(2))


def test_wrong_prefix_and_cross_architecture_fail_closed(fake_freezer):
    record,_,_=snapshot('W')
    col=PortfolioPhysicalTrajectoryCollector('W')
    col.append(barrier(0))
    col.append(barrier(1))
    with pytest.raises(ValueError,match='prefix count'):
        col.append(barrier(2,arch='S'),actors={6:record})
    other=PortfolioPhysicalTrajectoryCollector('S')
    other.append(barrier(0))
    other.append(barrier(1))
    with pytest.raises(ValueError,match='Wrong architecture'):
        other.append(barrier(2),actors={6:record})


def test_causal_provenance_and_native_probability_are_strict(fake_freezer):
    opts=context(available=3)
    opts['reported_csi'].recommended_rank[0,8]=2
    s=SConditionalActor().eval()
    with torch.no_grad():
        step=act_portfolio_world(architecture='S',actor=s,state=opts['state'],
            reported_csi=opts['reported_csi'],local_to_global=opts['local_to_global'],
            serving_cell_index=6,tx_power_w=1.,noise_power_w=.1,
            subcarriers_per_rbg=12,shortlist=(0,2,5),greedy=True)
    with pytest.raises(ValueError,match='Causal observation'):
        PortfolioRecordedDecision.capture(state=replace(opts['state'],tti_index=3),step=step)
    altered=replace(step.physical_action.native,logp=step.physical_action.native.logp+1.)
    physical=replace(step.physical_action,native=altered)
    with pytest.raises(ValueError,match='component likelihoods'):
        PortfolioRecordedDecision.capture(state=opts['state'],step=replace(step,physical_action=physical))


def test_x_requires_nonempty_pf_candidate_shortlist_in_world_runner():
    # Regression: previous X smoke skipped shortlist inside an elif branch,
    # so X operated on an empty PF candidate set and could never serve data.
    from run_phase4_portfolio_world_smoke import portfolio_shortlist
    for arch in ('R','S','W','X','P'):
        assert portfolio_shortlist(arch)==(0,1)
    assert portfolio_shortlist('T')==()
    with pytest.raises(ValueError):
        portfolio_shortlist('unknown')


def test_T_forced_harq_retry_is_replayed_without_selector_probability(fake_freezer):
    retry=(PublicHARQReservation(2,(1,),4,1,80),)
    record,actor,_=snapshot('T',retry=retry)
    assert record.forced_retry_ues==(2,)
    assert 2 in record.native_trace.selected_ids
    assert not bool(record.native_trace.subset.chosen[2])
    actor.zero_grad(set_to_none=True)
    replay=record.replay(actor)
    assert torch.allclose(record.old_logp,replay.logp,atol=1e-5)
