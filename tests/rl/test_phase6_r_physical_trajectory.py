"""Slice 5D1 collector contracts. These unit fixtures are not real Sionna PHY."""
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_physical_trajectory import (
    RPhysicalTrajectoryCollector, RRecordedDecision,
)
from tests.rl.test_phase6_r_actor import fullpool


def world(t, *, reward=0.0, costs=43, terminal=False, missing=None, actor_stages=()):
    cells = {}
    for c in range(21):
        if c == missing:
            continue
        cells[c] = SimpleNamespace(
            tti_index=t, reward=reward if c == 0 else 0.,
            costs=tuple(.01 for _ in range(costs)),
            terminated=terminal,
            prefix_count=8 if c in actor_stages else 0,
        )
    return SimpleNamespace(physical_tti=t, cells=cells, terminated=terminal)


def sample():
    full = fullpool()
    obs = from_phase4(full, (0, 2, 5))
    with torch.no_grad():
        tr = RRelationalActor().eval()(obs)
    return RRecordedDecision.capture(observation=obs, full_public=full, trace=tr)


def test_warmup_actor_drain_preserves_delayed_reward():
    a = sample()
    # Test fixture reports at physical TTI 2.
    collector = RPhysicalTrajectoryCollector()
    collector.append(world(0))
    # Here the fixture uses the same observation TTI as its source (2).
    collector.append(world(1))
    collector.append(world(2, actor_stages=(0,)), actors={0: a})
    collector.append(world(3, reward=7., terminal=True))
    trajectory = collector.freeze()
    assert trajectory.physical_feedback.shape == (4, 21, 44)
    assert trajectory.actor_ttis == (2,)
    assert trajectory.actor_presence[:,0].tolist() == [False, False, True, False]
    assert trajectory.physical_feedback[3,0,0].item() == 7.
    assert trajectory.at(3).actors == {}
    assert trajectory.terminal


def test_snapshots_are_detached_frozen_and_replayable():
    torch.manual_seed(42)
    full = fullpool()
    obs = from_phase4(full, (0,2,5))
    model = RRelationalActor().eval()
    with torch.no_grad():
        trace = model(obs)
    snapshot = RRecordedDecision.capture(observation=obs, full_public=full, trace=trace)
    with torch.no_grad():
        replay = model.rollout(snapshot.observation, actions=snapshot.actions)
    assert torch.equal(snapshot.legal_masks, replay.legal_masks)
    assert torch.allclose(snapshot.old_stage_logp, replay.stage_logp, atol=1e-5)
    assert not snapshot.old_stage_logp.requires_grad
    assert snapshot.observation.ue.device.type == 'cpu'
    assert snapshot.full_public.ue.device.type == 'cpu'
    assert snapshot.genuine.shape == (8,)
    orig = snapshot.full_public.ue[0,0].item()
    full.ue[0,0] = 12345.
    assert snapshot.full_public.ue[0,0].item() == orig


def test_wrong_tti_actor_and_incomplete_barrier_are_rejected():
    collector = RPhysicalTrajectoryCollector()
    with pytest.raises(ValueError, match='sequential'):
        collector.append(world(1))
    with pytest.raises(ValueError, match='21-cell'):
        collector.append(world(0, missing=20))
    with pytest.raises(ValueError, match='cost'):
        collector.append(world(0, costs=42))
    with pytest.raises(ValueError, match='wrong physical TTI'):
        collector.append(world(0, actor_stages=(0,)), actors={0: sample()})
    assert not collector._records


def test_no_fake_terminal_bootstrap_or_post_terminal_append():
    collector = RPhysicalTrajectoryCollector()
    collector.append(world(0))
    with pytest.raises(ValueError, match='terminal drain'):
        collector.freeze()
    open_rollout = collector.freeze(require_terminal=False)
    assert not open_rollout.terminal
    collector.append(world(1, terminal=True))
    with pytest.raises(ValueError, match='terminal physical TTI'):
        collector.append(world(2, terminal=True))
    assert collector.freeze().terminal


def test_wrong_prefix_count_is_rejected():
    collector = RPhysicalTrajectoryCollector()
    collector.append(world(0))
    collector.append(world(1))
    with pytest.raises(ValueError, match='eight stages'):
        collector.append(world(2), actors={0: sample()})
