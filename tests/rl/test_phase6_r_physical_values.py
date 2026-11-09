"""Slice 5D2A frozen critic / real-physical-clock alignment contracts.

All fixtures below are synthetic public tensors; this is NOT a GPU acceptance
or a claim of real-physics learned policy performance.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_prefix_ppo import RFrozenMultipliers
from oran_scheduler.rl.phase6_r_physical_trajectory import RPhysicalTrajectoryCollector, RRecordedDecision
from oran_scheduler.rl.phase6_r_physical_values import (
    RPhysicalCriticFrame, no_published_intercell_links, evaluate_physical_critic,
)
from tests.rl.test_phase6_r_network_critic import fixture


def public_cells(t):
    f = fixture().cells
    return {c: replace(f[c].full,tti_index=t,report_tti=t-1) for c in range(21)}


def action_for(p):
    obs=from_phase4(p,(0,2,33))
    with torch.no_grad():
        trace=RRelationalActor().eval()(obs,greedy=True)
    return RRecordedDecision.capture(observation=obs, full_public=p, trace=trace)


def transition(t, *, reward=0., terminal=False, actor=False):
    cells={c:SimpleNamespace(
        tti_index=t, reward=reward if c==0 else 0.,
        costs=(0.,)*43, terminated=terminal,
        prefix_count=8 if (actor and c==0) else 0,
    ) for c in range(21)}
    return SimpleNamespace(physical_tti=t,cells=cells,terminated=terminal)


def setup():
    torch.manual_seed(11)
    coll=RPhysicalTrajectoryCollector()
    coll.append(transition(0))
    frames=[]
    for t in (1,2,3):
        states=public_cells(t)
        actors={0:action_for(states[0])} if t in (1,2) else {}
        frames.append(RPhysicalCriticFrame.capture(
            tti_index=t,cells=states,links=no_published_intercell_links(decision_tti=t),
            actors=actors))
        coll.append(transition(t,reward=.5 if t==3 else 0.,
                               terminal=t==3, actor=bool(actors)),actors=actors)
    return coll.freeze(), frames


def test_complete_physical_timeline_and_delayed_reward():
    tr,frames=setup()
    critic=RNetworkV64().eval()
    price=RFrozenMultipliers.snapshot(torch.zeros(21,43))
    out=evaluate_physical_critic(trajectory=tr,frames=frames,critic=critic,
                                 frozen_multipliers=price,normalize_advantages=False)
    assert out.physical_ttis==(1,2,3)
    assert out.frozen_values.shape==(3,9,21,44)
    assert out.value_valid.shape==(3,9,21,44)
    assert out.temporal.physical_feedback.shape==(3,21,44)
    assert out.temporal.physical_feedback[2,0,0]==pytest.approx(.5)
    assert out.scalar_advantages.shape==(3,8)
    assert out.genuine[:,:,1:].count_nonzero()==0
    assert out.old_logp[:,:,1:].count_nonzero()==0
    assert not out.frozen_values.requires_grad
    assert not out.temporal.advantages.requires_grad
    assert torch.isfinite(out.scalar_advantages).all()
    assert torch.isfinite(out.frozen_values).all()
    assert not frames[0].links.valid.any()
    # There must be an actual mask for padding; don't train padded user heads.
    assert out.value_valid[:,:,:,2:].logical_not().any()


def test_missing_cell_or_report_is_not_invented():
    states=public_cells(1)
    with pytest.raises(ValueError, match='21'):
        RPhysicalCriticFrame.capture(tti_index=1,cells={c:p for c,p in states.items() if c!=20},
                                     links=no_published_intercell_links(decision_tti=1))
    states=public_cells(1)
    states[9]=replace(states[9],radio_complete=False)
    with pytest.raises(RuntimeError, match='Missing report'):
        RPhysicalCriticFrame.capture(tti_index=1,cells=states,
                                     links=no_published_intercell_links(decision_tti=1))
    states=public_cells(1)
    states[9]=replace(states[9],report_tti=1)
    with pytest.raises(ValueError, match='strictly before'):
        RPhysicalCriticFrame.capture(tti_index=1,cells=states,
                                     links=no_published_intercell_links(decision_tti=1))


def test_actor_critic_must_use_identical_public_snapshot():
    states=public_cells(1)
    actor=action_for(states[0])
    states[0]=replace(states[0],ue=states[0].ue.clone())
    states[0].ue[0,0]+=.01
    with pytest.raises(ValueError, match='differ'):
        RPhysicalCriticFrame.capture(tti_index=1,cells=states,
                                     links=no_published_intercell_links(decision_tti=1),
                                     actors={0:actor})


def test_no_dropping_nonzero_warmup_or_missing_drain_frames():
    tr,frames=setup()
    critic=RNetworkV64().eval()
    dual=RFrozenMultipliers.snapshot(torch.zeros(21,43))
    with pytest.raises(ValueError,match='every physical TTI'):
        evaluate_physical_critic(trajectory=tr,frames=frames[:-1],critic=critic,
                                 frozen_multipliers=dual)
    coll=RPhysicalTrajectoryCollector()
    coll.append(transition(0,reward=1.))
    # Reuse remaining frames/transition from the other trajectory without actor.
    for t in (1,2,3):
        coll.append(transition(t, terminal=t==3))
    with pytest.raises(ValueError,match='Cannot omit'):
        evaluate_physical_critic(trajectory=coll.freeze(),frames=[
            RPhysicalCriticFrame.capture(tti_index=t,cells=public_cells(t),
                links=no_published_intercell_links(decision_tti=t)) for t in (1,2,3)],
            critic=critic,frozen_multipliers=dual)


def test_real_predecision_offer_cost_retained_not_assigned_to_actor():
    tr, frames = setup()
    initial = tr.records[0]

    physical = initial.feedback.clone()
    physical[0, 1] = 0.7

    updated = replace(
        tr,
        records=(
            replace(initial, feedback=physical),
            *tr.records[1:],
        ),
    )

    critic = RNetworkV64().eval()
    dual = RFrozenMultipliers.snapshot(torch.zeros(21, 43))

    out = evaluate_physical_critic(
        trajectory=updated,
        frames=frames,
        critic=critic,
        frozen_multipliers=dual,
        normalize_advantages=False,
    )

    # Original TTI-0 cost remains in the physical record.
    assert updated.physical_feedback.shape == (4, 21, 44)
    assert updated.physical_feedback[0, 0, 1] == pytest.approx(0.7)

    # Actor-learning timeline begins at TTI 1.
    assert out.physical_ttis == (1, 2, 3)
    assert out.temporal.physical_feedback.shape == (3, 21, 44)
    assert out.temporal.physical_feedback[0, 0, 1] == 0

    # Later ACK reward must remain available.
    assert out.temporal.physical_feedback[-1, 0, 0] == pytest.approx(0.5)
