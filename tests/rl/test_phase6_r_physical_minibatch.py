"""Slice 5D2B: frozen real-physical timeline to PPO loss readiness.

Fixtures are synthetic public tensors; real-Sionna acceptance is the GPU job.
"""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_physical_trajectory import (
    RPhysicalTrajectoryCollector, RRecordedDecision,
)
from oran_scheduler.rl.phase6_r_physical_values import (
    RPhysicalCriticFrame, no_published_intercell_links, evaluate_physical_critic,
)
from oran_scheduler.rl.phase6_r_physical_minibatch import (
    prepare_physical_ppo_minibatch, replay_physical_ppo_dry_run,
)
from oran_scheduler.rl.phase6_r_prefix_ppo import RFrozenMultipliers
from tests.rl.test_phase6_r_physical_values import public_cells, transition


def make_batch():
    torch.manual_seed(6115)
    actor = RRelationalActor().eval()
    critic = RNetworkV64().eval()
    collector = RPhysicalTrajectoryCollector()
    collector.append(transition(0))
    frames = []
    for t in (1, 2, 3):
        cells = public_cells(t)
        decisions = {}
        if t < 3:
            obs = from_phase4(cells[0], (0, 2, 33))
            with torch.no_grad():
                trace = actor(obs, greedy=False)
            decisions[0] = RRecordedDecision.capture(
                observation=obs, full_public=cells[0], trace=trace)
        frames.append(RPhysicalCriticFrame.capture(
            tti_index=t, cells=cells,
            links=no_published_intercell_links(decision_tti=t),
            actors=decisions,
        ))
        collector.append(transition(t, reward=0.5 if t == 3 else 0.,
                                    terminal=t == 3, actor=bool(decisions)),
                         actors=decisions)
    physical = collector.freeze()
    prepared = evaluate_physical_critic(
        trajectory=physical, frames=frames, critic=critic,
        frozen_multipliers=RFrozenMultipliers.snapshot(torch.zeros(21,43)),
        normalize_advantages=False)
    batch = prepare_physical_ppo_minibatch(
        trajectory=physical, frames=frames, prepared=prepared)
    return actor, critic, physical, frames, prepared, batch


def test_complete_timeline_and_actor_presence():
    _, _, physical, frames, prepared, batch = make_batch()
    assert batch.timeline == (1,2,3)
    assert batch.actor_presence.shape == (3,21)
    assert batch.actor_presence[:,0].tolist() == [True,True,False]
    assert not batch.actor_presence[:,1:].any()
    assert batch.old_logp.shape == (3,8,21)
    assert batch.genuine.shape == (3,8,21)
    assert batch.feedback.shape == (3,21,44)
    assert batch.feedback[2,0,0] == pytest.approx(0.5)
    assert batch.value_targets.shape == (3,9,21,44)
    assert not batch.value_targets.requires_grad
    assert not batch.scalar_advantage.requires_grad
    assert not batch.genuine[-1].any()
    assert not batch.old_logp[-1].any()
    assert batch.active_stage_count == int(prepared.genuine.sum())


def test_exact_policy_replay_reference_losses_and_gradient_without_weight_change():
    actor, _, _, _, _, batch = make_batch()
    baseline = {k:v.detach().clone() for k,v in actor.state_dict().items()}
    result = replay_physical_ppo_dry_run(actor=actor, minibatch=batch)
    assert result.replayed_actor_cells == 2
    assert result.new_logp.shape == (3,8,21)
    assert result.entropy.shape == (3,8,21)
    assert result.policy.approx_kl_per_cell.item() == pytest.approx(0, abs=1e-5)
    assert result.policy.clipped_fraction.item() == pytest.approx(0, abs=1e-8)
    assert result.reference_value_loss.item() >= 0
    assert not result.policy.early_stop
    assert result.new_logp.requires_grad
    (result.policy.policy_loss-result.policy.entropy_bonus).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in actor.parameters())
    assert all(torch.equal(v, baseline[k]) for k,v in actor.state_dict().items())


def test_reject_omitted_drain_feedback():
    actor, _, physical, frames, prepared, _ = make_batch()
    with pytest.raises(ValueError,match='every post-warmup'):
        prepare_physical_ppo_minibatch(
            trajectory=physical, frames=frames[:-1], prepared=prepared)


def test_reject_corrupted_old_action_likelihood():
    _,_,physical,frames,prepared,_ = make_batch()
    old = prepared.old_logp.clone()
    old[0,0,0] += 0.5
    with pytest.raises(ValueError,match='old log probability'):
        prepare_physical_ppo_minibatch(
            trajectory=physical, frames=frames,
            prepared=replace(prepared, old_logp=old))


def test_reject_physical_feedback_tampering():
    _,_,physical,frames,prepared,_=make_batch()
    fake=prepared.temporal.physical_feedback.clone()
    fake[2,0,0] += 1.0
    with pytest.raises(ValueError,match='altered physical feedback'):
        prepare_physical_ppo_minibatch(
            trajectory=physical,frames=frames,
            prepared=replace(prepared,temporal=replace(prepared.temporal,
                                                       physical_feedback=fake)))


def test_reject_fake_decision_in_silent_cell():
    _,_,physical,frames,prepared,_=make_batch()
    genuine=prepared.genuine.clone()
    genuine[2,0,13]=True
    with pytest.raises(ValueError,match='Silent cell/drain'):
        prepare_physical_ppo_minibatch(
            trajectory=physical,frames=frames,
            prepared=replace(prepared,genuine=genuine))


def test_reject_genuine_mask_not_matching_legal_options():
    _,_,physical,frames,prepared,_=make_batch()
    genuine=prepared.genuine.clone()
    genuine[0,:,0] = ~genuine[0,:,0]
    with pytest.raises(ValueError,match='PPO stage mask'):
        prepare_physical_ppo_minibatch(
            trajectory=physical,frames=frames,
            prepared=replace(prepared,genuine=genuine))
