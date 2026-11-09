"""CPU contract tests for the first physical-trajectory PPO parameter update."""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.rl.phase6_r_physical_update import update_once_from_physical_minibatch
from tests.rl.test_phase6_r_physical_minibatch import make_batch


def test_real_physical_targets_update_both_networks_and_preserve_evidence():
    torch.set_num_threads(2)
    actor, critic, _, _, _, batch = make_batch()
    original_actor = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    original_critic = {k: v.detach().clone() for k, v in critic.state_dict().items()}
    original_logp = batch.old_logp.clone()
    original_targets = batch.value_targets.clone()
    original_feedback = batch.feedback.clone()
    out = update_once_from_physical_minibatch(
        actor=actor, critic=critic, minibatch=batch,
        critic_pairs=((0, 0), (1, 8)),  # fast subsampled critic smoke
    )
    assert out.physical_ttis == 3
    assert out.genuine_stages == batch.active_stage_count
    assert out.critic_stage_forwards == 2
    assert out.actor_changed_tensors > 0
    assert out.critic_changed_tensors > 0
    assert out.actor_gradient_norm > 0
    assert out.critic_gradient_norm > 0
    assert out.post_update_kl_per_cell <= .02
    assert any(not torch.equal(v, original_actor[k]) for k,v in actor.state_dict().items())
    assert any(not torch.equal(v, original_critic[k]) for k,v in critic.state_dict().items())
    assert torch.equal(original_logp, batch.old_logp)
    assert torch.equal(original_targets, batch.value_targets)
    assert torch.equal(original_feedback, batch.feedback)


def test_reject_empty_policy_batch_without_changing_weights():
    actor, critic, _, _, _, batch = make_batch()
    saved = {k: v.detach().clone() for k,v in actor.state_dict().items()}
    invalid = replace(batch, genuine=torch.zeros_like(batch.genuine))
    with pytest.raises(ValueError, match='No genuine'):
        update_once_from_physical_minibatch(
            actor=actor, critic=critic, minibatch=invalid,
            critic_pairs=((0, 0),),
        )
    assert all(torch.equal(saved[k], v) for k,v in actor.state_dict().items())


def test_reject_invalid_critic_sampling():
    actor, critic, _, _, _, batch = make_batch()
    with pytest.raises(ValueError, match='Invalid critic minibatch'):
        update_once_from_physical_minibatch(
            actor=actor, critic=critic, minibatch=batch,
            critic_pairs=((100, 2),),
        )
