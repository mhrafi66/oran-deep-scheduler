"""X native component replay: physical PPO is NOT a final prefix-value trainer."""
from dataclasses import replace
import torch
import pytest
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor,XPublicAux
from oran_scheduler.rl.portfolio.x_physical_ppo import x_replay_component_tensor
from test_phase6_r_actor import fullpool
from test_physical_bridge import fake_freezer


def test_actor_native_components_are_differentiable_and_exact():
    obs=from_phase4(fullpool(available=3),(0,2,5))
    raw=torch.zeros(10,4);raw[:3,0]=64
    rates=torch.zeros(10,18);rates[:3,:3]=40
    aux=XPublicAux(raw,rates,'published:x-v12-contract')
    torch.manual_seed(302)
    actor=XCompletionBundleActor()
    with torch.no_grad():
        old=actor(obs,aux,greedy=False)
    live=actor(obs,aux,goal_actions=old.goal_actions,
               bundle_actions=old.bundle_actions,residual_actions=old.actions)
    assert live.component_logps.shape==(16,)
    assert torch.equal(live.genuine_components,old.genuine_components)
    assert torch.allclose(live.component_logps,old.component_logps,atol=2e-5)
    assert torch.allclose(live.logp,live.component_logps.sum(),atol=2e-5)
    live.component_logps[live.genuine_components].sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and
               p.grad.abs().sum()>0 for p in actor.parameters())


def test_physical_batch_rejects_wrong_architecture():
    from oran_scheduler.rl.portfolio.x_physical_ppo import make_x_physical_ppo_batch
    with pytest.raises(ValueError,match='native X'):
        make_x_physical_ppo_batch(None,torch.zeros(21,43))


def test_x_physical_actor_step_uses_delayed_feedback_and_rejects_wrong_reference(fake_freezer):
    from dataclasses import replace
    from types import MappingProxyType
    import copy
    from oran_scheduler.rl.portfolio.physical_trajectory import (
        PortfolioPhysicalTrajectory, PortfolioPhysicalTTIRecord)
    from oran_scheduler.rl.portfolio.x_physical_ppo import (
        make_x_physical_ppo_batch,x_physical_ppo_actor_step)
    from test_physical_trajectory import snapshot
    torch.manual_seed(500)
    actor=XCompletionBundleActor()
    records=[]
    for t in range(6):
        feedback=torch.zeros(21,44,dtype=torch.float64)
        if t==4:
            feedback[6,0]=8.0  # delayed completion, not goal/proposal reward
        if t==1:
            feedback[2,1]=0.25 # full 21-cell cost, not only actor cell
        actors={}
        if t in (1,2,3):
            old, _, _=snapshot('X',model=actor)
            old=replace(old,observation=replace(old.observation,tti_index=t))
            actors={6:old}
        records.append(PortfolioPhysicalTTIRecord(t,feedback,MappingProxyType(actors),t==5))
    trajectory=PortfolioPhysicalTrajectory('X',tuple(records))
    batch=make_x_physical_ppo_batch(trajectory,torch.zeros(21,43))
    assert batch.physical_ttis==6
    assert batch.timely_reward==8.
    assert batch.advantages.shape==(6,21,16)
    assert batch.advantages[3,6,0]>batch.advantages[2,6,0]
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
    step=x_physical_ppo_actor_step(actor=actor,reference=reference,
          optimizer=optimizer,batch=batch,lr_guard_max_log_ratio=.75)
    assert step.accepted
    assert step.changed_parameter_tensors>0
    assert step.genuine_components>0
    assert step.active_world_ttis==3
    assert step.gradient_norm>0
    assert step.baseline=='zero-prefix-value-diagnostic-only'
    assert all(p.grad is None for p in reference.parameters())
    with torch.no_grad():
        for p in reference.parameters():
            p.mul_(0.)
    with pytest.raises(ValueError,match='does not reproduce'):
        x_physical_ppo_actor_step(actor=actor,reference=reference,
            optimizer=optimizer,batch=batch)
