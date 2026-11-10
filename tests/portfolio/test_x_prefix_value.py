"""X v1.3 causal prefix value and real-GAE PPO acceptance contracts."""
from dataclasses import replace
from types import MappingProxyType
import copy
import torch
import pytest
from test_physical_bridge import fake_freezer
from test_physical_trajectory import snapshot
from test_w_value_critic import public_world
from oran_scheduler.rl.portfolio.w_value_critic import capture_w_causal_value_frame
from oran_scheduler.rl.portfolio.physical_trajectory import (PortfolioPhysicalTrajectory,
    PortfolioPhysicalTTIRecord)
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.x_prefix_value import (x_causal_prefix_features,
    make_x_causal_prefix_batch,XFullPoolPrefixValue,train_x_prefix_value_once)
from oran_scheduler.rl.portfolio.x_physical_ppo import (make_x_physical_ppo_batch,
    x_physical_ppo_actor_step)
from oran_scheduler.rl.portfolio.physical_returns import (completed_cohort_targets,
    physical_boundary_gae)


def x_cohort(actor):
    records=[]
    for t in range(6):
        feedback=torch.zeros(21,44,dtype=torch.float64)
        if t==4:
            feedback[6,0]=8.
        if t==1:
            feedback[2,1]=.25
        actors={}
        if t in (1,2,3):
            snap,_,_=snapshot('X',model=actor)
            snap=replace(snap,observation=replace(snap.observation,tti_index=t))
            actors[6]=snap
        records.append(PortfolioPhysicalTTIRecord(t,feedback,MappingProxyType(actors),t==5))
    traj=PortfolioPhysicalTrajectory('X',tuple(records))
    frames=tuple(capture_w_causal_value_frame(public_world(t,second_ue=True)) for t in range(6))
    return traj,frames


def test_x_prefix_features_cannot_see_future_native_actions(fake_freezer):
    torch.manual_seed(508)
    snap,_,_=snapshot('X')
    first=x_causal_prefix_features(snap)
    assert first.shape==(16,14)
    assert first[0,0]==0
    assert first[0,1]==1 and first[0,2]==0
    assert first[1,2]==1
    assert first[8,3]==1
    assert torch.isfinite(first).all()
    # The final residual stage is AFTER every previous prefix state.
    # Replacing that future action MUST NOT change any of 16 value inputs.
    altered=copy.deepcopy(snap.native_trace)
    altered.actions[7]=0
    later=x_causal_prefix_features(replace(snap,native_trace=altered))
    assert torch.equal(first,later)
    # Mutating the current bundle decision may alter LATER prefixes, but
    # not the initial goal and bundle inputs before that decision.
    altered=copy.deepcopy(snap.native_trace)
    if int(altered.goal_actions[0])>0 and altered.proposals[0]:
        altered.bundle_actions[0]=0 if int(altered.bundle_actions[0])>0 else 1
        changed=x_causal_prefix_features(replace(snap,native_trace=altered))
        assert torch.equal(first[:2],changed[:2])
    # The full future PHY allocation is never consulted by this builder.
    with pytest.raises(ValueError,match='recorded X'):
        x_causal_prefix_features(None)


def test_x_prefix_value_all_21_cells_frozen_before_phy(fake_freezer):
    torch.manual_seed(509)
    actor=XCompletionBundleActor()
    traj,frames=x_cohort(actor)
    batch=make_x_causal_prefix_batch(trajectory=traj,frames=frames)
    assert batch.prefix.shape==(6,21,16,14)
    assert batch.genuine.shape==(6,21,16)
    assert batch.public.ue_valid[...,19].all()
    assert int(batch.genuine.sum())>0
    assert not batch.genuine[:,20].any()
    critic=XFullPoolPrefixValue()
    cold=critic(batch)
    assert cold.shape==(6,21,16,44)
    assert not cold.abs().any()
    duals=torch.zeros(21,43,dtype=torch.float64)
    targets=completed_cohort_targets(traj,duals)
    gae=physical_boundary_gae(targets,torch.zeros(7,21,44,dtype=torch.float64))
    opt=torch.optim.Adam(critic.parameters(),lr=2e-4)
    result=train_x_prefix_value_once(critic=critic,optimizer=opt,batch=batch,
        component_value_targets=gae.component_value_targets)
    assert result.changed_parameter_tensors>0
    assert result.gradient_norm>0
    assert result.loss_before>0
    assert torch.isfinite(critic(batch)).all()
    assert float(critic(batch).detach().abs().max())>0
    with pytest.raises(ValueError,match='real component targets'):
        train_x_prefix_value_once(critic=critic,optimizer=opt,batch=batch,
            component_value_targets=torch.zeros(6,21,43))


def test_x_stage_advantage_frozen_prefix_and_physical_clock(fake_freezer):
    torch.manual_seed(510)
    actor=XCompletionBundleActor()
    traj,_=x_cohort(actor)
    T=len(traj.records)
    zero=torch.zeros(21,43,dtype=torch.float64)
    prefix=torch.zeros(T,21,16,44,dtype=torch.float64)
    base=make_x_physical_ppo_batch(traj,zero)
    learned_zero=make_x_physical_ppo_batch(traj,zero,frozen_prefix_values=prefix)
    assert torch.equal(base.advantages,learned_zero.advantages)
    assert learned_zero.baseline.startswith('frozen-causal')
    prefix[2,6,3,0]=2.1
    adjusted=make_x_physical_ppo_batch(traj,zero,frozen_prefix_values=prefix)
    assert adjusted.advantages[2,6,3].item()==pytest.approx(base.advantages[2,6,3].item()-0.1)
    assert torch.equal(adjusted.advantages[2,6,0],base.advantages[2,6,0])
    assert torch.equal(adjusted.advantages[3],base.advantages[3])
    assert prefix[2,6,3,0]==2.1  # caller's frozen snapshot untouched
    with pytest.raises(ValueError,match='frozen'):
        make_x_physical_ppo_batch(traj,zero,frozen_prefix_values=prefix[:5])
    # Exact frozen generating trace still gates the policy update.
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    opt=torch.optim.Adam(actor.parameters(),lr=1e-4)
    step=x_physical_ppo_actor_step(actor=actor,reference=reference,
        optimizer=opt,batch=learned_zero,lr_guard_max_log_ratio=.75)
    assert step.accepted and step.changed_parameter_tensors>0
    assert 'frozen-causal' in step.baseline


def test_x_physical_world_runner_capture_is_separately_opted_in():
    import inspect
    from run_phase4_portfolio_world_smoke import evaluate_portfolio
    sig=inspect.signature(evaluate_portfolio)
    assert sig.parameters['capture_x_value_frames'].default is False
    assert sig.parameters['capture_w_value_frames'].default is False
