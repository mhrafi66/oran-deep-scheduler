"""CPU tests: persistent Adam, atomic resumable checkpoints, no stale PPO data."""
from pathlib import Path

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_physical_update import update_once_from_physical_minibatch
from oran_scheduler.rl.phase6_r_iterative_training import (
    make_optimizers, save_checkpoint, restore_checkpoint, run_campaign,
)
from tests.rl.test_phase6_r_physical_minibatch import make_batch


def test_persistent_adam_update_and_checkpoint_resume(tmp_path):
    torch.set_num_threads(2)
    actor, critic, _, _, _, minibatch = make_batch()
    actor_opt, critic_opt = make_optimizers(actor, critic)
    initial_actor = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    outcome = update_once_from_physical_minibatch(
        actor=actor, critic=critic, minibatch=minibatch,
        actor_optimizer=actor_opt, critic_optimizer=critic_opt,
        critic_pairs=((0, 0), (1, 8)),
    )
    assert outcome.actor_changed_tensors > 0 and outcome.critic_changed_tensors > 0
    assert actor_opt.state and critic_opt.state
    assert any(not torch.equal(v, initial_actor[k]) for k, v in actor.state_dict().items())
    history = [{'episode':1, 'post_update_kl_per_cell':outcome.post_update_kl_per_cell}]
    path = save_checkpoint(
        tmp_path, completed=1, seed=20261110, actor=actor, critic=critic,
        actor_optimizer=actor_opt, critic_optimizer=critic_opt,
        actor_lr=1e-5, critic_lr=2e-5, history=history,
    )
    fresh_actor, fresh_critic = RRelationalActor(), RNetworkV64()
    new_actor_opt, new_critic_opt = make_optimizers(fresh_actor, fresh_critic)
    n, h = restore_checkpoint(
        path, seed=20261110, actor=fresh_actor, critic=fresh_critic,
        actor_optimizer=new_actor_opt, critic_optimizer=new_critic_opt,
        actor_lr=1e-5, critic_lr=2e-5,
    )
    assert n == 1 and h == history
    assert all(torch.equal(v, fresh_actor.state_dict()[k]) for k,v in actor.state_dict().items())
    assert all(torch.equal(v, fresh_critic.state_dict()[k]) for k,v in critic.state_dict().items())
    assert len(actor_opt.state) == len(new_actor_opt.state) > 0
    assert len(critic_opt.state) == len(new_critic_opt.state) > 0
    for first, second in zip(actor_opt.state.values(), new_actor_opt.state.values()):
        assert torch.equal(first['exp_avg'], second['exp_avg'])
        assert torch.equal(first['step'], second['step'])
    with pytest.raises(ValueError, match='seed mismatch'):
        restore_checkpoint(path, seed=7, actor=fresh_actor, critic=fresh_critic,
                           actor_optimizer=new_actor_opt, critic_optimizer=new_critic_opt,
                           actor_lr=1e-5, critic_lr=2e-5)


def test_resume_at_completed_count_does_not_reuse_trajectory(tmp_path):
    actor, critic = RRelationalActor(), RNetworkV64()
    actor_opt, critic_opt = make_optimizers(actor, critic)
    save_checkpoint(tmp_path, completed=1, seed=123,
                    actor=actor, critic=critic,
                    actor_optimizer=actor_opt, critic_optimizer=critic_opt,
                    actor_lr=1e-5, critic_lr=2e-5, history=[{'episode':1, 'post_update_kl_per_cell':0.0}])
    def forbidden(*args):
        raise AssertionError('No fresh trajectory should be collected')
    history = run_campaign(actor=RRelationalActor(), critic=RNetworkV64(),
                           episode_producer=forbidden, run_dir=tmp_path,
                           episodes=1, seed=123, resume=True)
    assert len(history) == 1 and history[0]['episode'] == 1


def test_failed_critic_rollback_restores_actor_and_adam(monkeypatch):
    torch.set_num_threads(2)
    actor, critic, _, _, _, minibatch = make_batch()
    ao, co = make_optimizers(actor, critic)
    a0 = {k: v.detach().clone() for k,v in actor.state_dict().items()}
    c0 = {k: v.detach().clone() for k,v in critic.state_dict().items()}
    def failing_critic(*args, **kwargs):
        raise RuntimeError('synthetic critic failure after actor optimizer step')
    monkeypatch.setattr(critic, 'forward', failing_critic)
    with pytest.raises(RuntimeError, match='synthetic critic failure'):
        update_once_from_physical_minibatch(
            actor=actor, critic=critic, minibatch=minibatch,
            actor_optimizer=ao, critic_optimizer=co,
            critic_pairs=((0,0),),
        )
    assert all(torch.equal(v, a0[k]) for k,v in actor.state_dict().items())
    assert all(torch.equal(v, c0[k]) for k,v in critic.state_dict().items())
    assert not ao.state and not co.state, 'Adam state was not rolled back'


def test_reject_optimizer_attached_to_wrong_actor():
    actor, critic, _, _, _, minibatch = make_batch()
    wrong_actor = RRelationalActor()
    ao = torch.optim.Adam(wrong_actor.parameters(), lr=1e-5)
    co = torch.optim.Adam(critic.parameters(), lr=2e-5)
    with pytest.raises(ValueError, match='optimizer is not attached'):
        update_once_from_physical_minibatch(
            actor=actor, critic=critic, minibatch=minibatch,
            actor_optimizer=ao, critic_optimizer=co,
            critic_pairs=((0,0),),
        )


def test_two_fresh_on_policy_updates_persist_one_adam_state(tmp_path):
    from oran_scheduler.rl.phase6_r_actor import from_phase4
    from oran_scheduler.rl.phase6_r_physical_trajectory import (
        RPhysicalTrajectoryCollector, RRecordedDecision,
    )
    from oran_scheduler.rl.phase6_r_physical_values import (
        RPhysicalCriticFrame, no_published_intercell_links, evaluate_physical_critic,
    )
    from oran_scheduler.rl.phase6_r_physical_minibatch import prepare_physical_ppo_minibatch
    from oran_scheduler.rl.phase6_r_prefix_ppo import RFrozenMultipliers
    from tests.rl.test_phase6_r_physical_values import public_cells, transition

    torch.set_num_threads(2)
    actor, critic = RRelationalActor().eval(), RNetworkV64().eval()
    called = []
    def fresh_actor_rollout(a, c, episode, base_seed):
        assert a is actor and c is critic
        called.append(episode)
        torch.manual_seed(base_seed+episode)
        collector = RPhysicalTrajectoryCollector()
        collector.append(transition(0))
        frames = []
        for t in (1, 2, 3):
            public = public_cells(t)
            decisions = {}
            if t < 3:
                obs = from_phase4(public[0], (0,2,33))
                with torch.no_grad():
                    trace = a(obs, greedy=False)
                decisions[0] = RRecordedDecision.capture(
                    observation=obs, full_public=public[0], trace=trace)
            frames.append(RPhysicalCriticFrame.capture(
                tti_index=t, cells=public,
                links=no_published_intercell_links(decision_tti=t),
                actors=decisions))
            collector.append(transition(t, reward=.5 if t == 3 else 0.,
                                        terminal=t == 3, actor=bool(decisions)),
                             actors=decisions)
        physical = collector.freeze()
        prepared = evaluate_physical_critic(
            trajectory=physical, frames=frames, critic=c,
            frozen_multipliers=RFrozenMultipliers.snapshot(torch.zeros(21,43)),
            normalize_advantages=False)
        batch = prepare_physical_ppo_minibatch(
            trajectory=physical, frames=frames, prepared=prepared)
        return batch, {'test_fresh_episode':episode}

    history = run_campaign(
        actor=actor, critic=critic, episode_producer=fresh_actor_rollout,
        run_dir=tmp_path, episodes=2, seed=1701,
        critic_pairs=((0,0), (1,8)),
    )
    assert called == [0,1], 'Second update did not obtain fresh actor evidence'
    assert len(history) == 2
    assert [r['physical']['test_fresh_episode'] for r in history] == [0,1]
    state = torch.load(tmp_path/'latest.pt', map_location='cpu', weights_only=True)
    assert state['completed'] == 2
    assert state['actor_optimizer']['state']
    assert all(int(s['step']) == 2 for s in state['actor_optimizer']['state'].values())
    assert all(int(s['step']) == 2 for s in state['critic_optimizer']['state'].values())
