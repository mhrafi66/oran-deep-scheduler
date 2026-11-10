"""W v0.7 on-policy physical-time training boundaries; CPU synthetic events.

These tests prove actor gradients from physically-timed *test* feedback, not
that a real Sionna GPU optimizer update has already succeeded on CHPC.
"""
from dataclasses import replace
from types import MappingProxyType
import copy

import pytest
import torch

from oran_scheduler.rl.portfolio.physical_trajectory import (
    PortfolioPhysicalTrajectory, PortfolioPhysicalTTIRecord,
)
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_physical_vmpo import (
    make_w_physical_actor_batch, w_physical_vmpo_actor_update,
)
from test_physical_trajectory import snapshot
from test_physical_bridge import fake_freezer


def recorded_w_cohort(model):
    records = []
    for t in range(6):
        feedback = torch.zeros(21,44,dtype=torch.float64)
        if t == 4:
            feedback[6,0] = 8.0  # Causal delayed completion (no premature grant reward)
        if t == 1:
            feedback[2,1] = 0.5  # All 21 cells count, even when actor cell is 6
        actors={}
        if t in (1,2,3):
            snap, _, _ = snapshot('W', model=model)
            obs = replace(snap.observation, tti_index=t)
            actors = {6: replace(snap, observation=obs)}
        records.append(PortfolioPhysicalTTIRecord(
            tti_index=t, feedback=feedback,
            actors=MappingProxyType(actors),
            terminated=(t == 5),
        ))
    return PortfolioPhysicalTrajectory('W', tuple(records))


def test_real_time_W_batch_requires_explicit_cold_start(fake_freezer):
    torch.manual_seed(123)
    model=WWholeGroupActor()
    t=recorded_w_cohort(model)
    with pytest.raises(ValueError, match='critic timeline'):
        make_w_physical_actor_batch(t,torch.zeros(21,43))
    duals=torch.zeros(21,43)
    duals[2,0]=1.
    b=make_w_physical_actor_batch(
        t,duals,allow_zero_baseline_diagnostic=True)
    assert b.decision_ttis==(1,2,3)
    assert b.physical_ttis==6
    assert b.timely_reward==8.
    assert b.scalar_advantages[2].item()==pytest.approx((8*.95)/21)
    assert b.scalar_advantages[1].item()==pytest.approx((8*.95**2)/21)
    assert b.scalar_advantages[0].item()==pytest.approx((8*.95**3-0.5)/21)
    assert b.scalar_advantages[2]>b.scalar_advantages[1]>b.scalar_advantages[0]
    assert b.baseline=='explicit-zero-value-diagnostic'
    with pytest.raises(ValueError, match='completed-cohort'):
        make_w_physical_actor_batch(
            replace(t, records=t.records[:-1]), torch.zeros(21,43),
            allow_zero_baseline_diagnostic=True)
    with pytest.raises(ValueError, match='Critic needs'):
        make_w_physical_actor_batch(
            t,torch.zeros(21,43),frozen_predecision_values=torch.zeros(6,21,44))


def test_w_real_delayed_return_vmpo_replay_and_optimizer(fake_freezer):
    torch.manual_seed(456)
    actor=WWholeGroupActor()
    t=recorded_w_cohort(actor)
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    batch=make_w_physical_actor_batch(
        t, torch.zeros(21,43),allow_zero_baseline_diagnostic=True)
    optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
    result=w_physical_vmpo_actor_update(
        actor=actor,frozen_reference=reference, optimizer=optimizer,batch=batch)
    assert result.changed_parameter_tensors>0
    assert result.gradient_norm>0
    assert result.sampled_world_ttis==3
    assert len(result.elite_world_ttis)==2
    assert result.reference_kl_before==pytest.approx(0,abs=1e-6)
    assert result.reference_kl_after>=-1e-6
    assert result.reward_feedback_sum==8
    assert result.learning_source=='real physical ACK/deadline/cost GAE'
    assert all(p.grad is None for p in reference.parameters())


def test_w_rejects_different_reference_and_changed_duals(fake_freezer):
    torch.manual_seed(789)
    actor=WWholeGroupActor()
    t=recorded_w_cohort(actor)
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    batch=make_w_physical_actor_batch(
        t,torch.zeros(21,43),allow_zero_baseline_diagnostic=True)
    with torch.no_grad():
        reference.member[0].weight.mul_(0.)
        reference.final.weight.mul_(0.)
    with pytest.raises(ValueError, match='does not reproduce recorded behavior'):
        w_physical_vmpo_actor_update(actor=actor,frozen_reference=reference,
            optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4),batch=batch)
    modified=replace(t.records[1].actors[6], dual_version=999)
    records=list(t.records)
    records[1]=replace(records[1],actors=MappingProxyType({6:modified}))
    with pytest.raises(ValueError, match='Dual version'):
        make_w_physical_actor_batch(replace(t,records=tuple(records)),torch.zeros(21,43),
                                    allow_zero_baseline_diagnostic=True)
