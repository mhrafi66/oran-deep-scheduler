"""X evidence-gated native PPO (x_evidence_gate.py).

Batches built here are CONSTRUCTED: real native X traces from the fake-PHY fixture with chosen advantages. They test the
update rule (calibration of the agreement test, exact equivalence with native PPO, direction of gated updates, valid STOP
preservation, checkpoint boundary), not physical correctness of any STOP decision."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from oran_scheduler.rl.portfolio.campaign_contract import validate_config
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTTIRecord
from oran_scheduler.rl.portfolio.prefix_training import prefix_ppo_epochs, replay_components
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.x_evidence_gate import (XUpdateGate, pooled_prefix_ppo_epochs, sign_flip_agreement,
                                                         surrogate_gradient)
from oran_scheduler.utils.repro_trace import digest
from test_physical_bridge import fake_freezer
from test_physical_trajectory import snapshot

GATE = dict(block_cohorts=6, alpha=.05, statistic='sign-flip-unit-direction-v1')


def x_actor(goal_stop=50.):
    torch.manual_seed(3311)
    actor = XCompletionBundleActor()
    with torch.no_grad():
        actor.head.goal_stop.fill_(goal_stop)        # goal STOP first: residual stage 0 starts from an empty prefix
    return actor


def batch_from(snap, advantages, *, scale=1.):
    record = PortfolioPhysicalTTIRecord(0, torch.zeros(21, 44), {6: snap}, False)
    adv = {(0, 6, j): float(v) for j, v in enumerate(advantages)}
    return NS(trajectory=NS(records=[record]), frames=(None,), advantages=adv, advantage_scale=scale)


def test_config_option_is_x_only_and_needs_attainable_alpha():
    c = json.loads(Path('configs/temporal/X.json').read_text())
    assert c['x_update_gate'] == GATE
    validate_config(c)
    for bad in (dict(GATE, block_cohorts=5), dict(GATE, alpha=.2), dict(GATE, statistic='split-half'), {'block_cohorts': 6}):
        with pytest.raises(ValueError):
            validate_config(dict(c, x_update_gate=bad))
    r = json.loads(Path('configs/temporal/R.json').read_text())
    with pytest.raises(ValueError):
        validate_config(dict(r, x_update_gate=GATE))
    native = {k: v for k, v in c.items() if k != 'x_update_gate'}
    assert IndependentLearner('X', XCompletionBundleActor(), validate_config(native)).x_gate is None


def test_sign_flip_test_is_calibrated_under_symmetric_noise_and_detects_agreement():
    g = torch.Generator().manual_seed(77)
    rejections = sum(sign_flip_agreement([torch.randn(500, generator=g, dtype=torch.float64) for _ in range(6)])['p_value'] <= .05
                     for _ in range(400))
    assert 4 <= rejections <= 24                     # exact level 1/32 = 0.031 -> expectation 12.5 of 400
    mean = torch.randn(500, generator=g, dtype=torch.float64)
    agree = sign_flip_agreement([mean + .3 * torch.randn(500, generator=g, dtype=torch.float64) for _ in range(6)])
    assert agree['p_value'] == 1 / 32 and agree['mean_pairwise_cosine'] > .8
    opposed = sign_flip_agreement([mean, -mean, mean, -mean, mean, -mean])
    assert opposed['p_value'] > .5
    with pytest.raises(ValueError):
        sign_flip_agreement([mean, torch.zeros(500, dtype=torch.float64)])


def test_pooled_ppo_with_one_cohort_is_native_prefix_ppo_exactly(fake_freezer):
    actor = x_actor(); snap, _, _ = snapshot('X', model=actor)
    batch = batch_from(snap, torch.linspace(-1, 1, 16))
    A, B = copy.deepcopy(actor), copy.deepcopy(actor)
    ra = prefix_ppo_epochs(A, copy.deepcopy(actor).eval().requires_grad_(False), torch.optim.Adam(A.parameters(), lr=1e-4),
                           batch, epochs=2)
    rb = pooled_prefix_ppo_epochs(B, copy.deepcopy(actor).eval().requires_grad_(False), torch.optim.Adam(B.parameters(), lr=1e-4),
                                  [batch], epochs=2)
    assert [r['accepted'] for r in ra] == [r['accepted'] for r in rb]
    assert all(torch.equal(v, B.state_dict()[k]) for k, v in A.state_dict().items())


def test_surrogate_gradient_is_the_native_first_epoch_gradient(fake_freezer):
    actor = x_actor(); snap, _, _ = snapshot('X', model=actor)
    batch = batch_from(snap, torch.linspace(-1, 1, 16))
    g = surrogate_gradient(actor, batch, entropy_coefficient=.001)
    captured = {}
    opt = torch.optim.SGD(actor.parameters(), lr=0.)
    def capture(*a, **kw):
        captured['g'] = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().double() for p in actor.parameters()])
    opt.step = capture
    prefix_ppo_epochs(actor, copy.deepcopy(actor).eval().requires_grad_(False), opt, batch, epochs=1, max_grad_norm=1e9)
    assert torch.allclose(g, captured['g'], rtol=1e-6, atol=1e-12)


def gated_learner():
    c = json.loads(Path('configs/temporal/X.json').read_text())
    learner = IndependentLearner('X', x_actor(), validate_config(c))
    with torch.no_grad():
        learner.actor.head.goal_stop.fill_(50.)       # initialize_phase4 does not touch the free STOP scalar
    return learner


def run_block(learner, batches):
    out = []
    reference = copy.deepcopy(learner.actor).eval().requires_grad_(False)
    for b in batches:
        out.append(learner._x_gated_update(b, reference, .001))
    return out


def test_gate_withholds_noise_and_leaves_actor_and_optimizer_untouched(fake_freezer):
    learner = gated_learner(); snap, _, _ = snapshot('X', model=learner.actor)
    g = torch.Generator().manual_seed(5)
    batches = [batch_from(snap, torch.randn(16, generator=g)) for _ in range(6)]
    actor, opt = digest(learner.actor.state_dict()), digest(learner.optimizers['actor'].state_dict())
    results = run_block(learner, batches)
    assert [r[1]['decision'] for r in results[:5]] == ['collecting block'] * 5
    final = results[-1][1]
    assert final['p_value'] > .05 and final['decision'].startswith('withheld') and results[-1][0] == []
    assert digest(learner.actor.state_dict()) == actor and digest(learner.optimizers['actor'].state_dict()) == opt
    assert learner.commit_boundary()


def goal_snapshot(learner, want_stop):
    """A real native trace whose first (genuine) goal call sampled STOP, or sampled a UE goal."""
    with torch.no_grad():
        learner.actor.head.goal_stop.fill_(0.)
    for seed in range(200):
        torch.manual_seed(seed)
        snap, _, _ = snapshot('X', model=learner.actor)
        if bool(snap.genuine[0]) and (int(snap.native_trace.goal_actions[0]) == 0) == want_stop:
            return snap
    raise AssertionError('fixture never produced the requested goal choice')


@pytest.mark.parametrize('want_stop', [True, False])
@pytest.mark.parametrize('sign', [+1., -1.])
def test_gate_opens_on_agreement_and_moves_in_the_measured_direction(fake_freezer, sign, want_stop):
    """Consistent evidence on one goal call. STOP recorded and measured better (+): its probability rises, so a valid
    STOP is learned rather than banned; UE goal recorded and measured better (+): that goal rises; (-) reverses both."""
    learner = gated_learner(); snap = goal_snapshot(learner, want_stop)
    adv = torch.zeros(16); adv[0] = sign                  # component 0 = first goal call
    before = float(replay_components(learner.actor, snap)[0][0])
    results = run_block(learner, [batch_from(snap, adv) for _ in range(6)])
    gate = results[-1][1]
    assert gate['p_value'] == 1 / 32 and gate['decision'] == 'pooled PPO update'
    after = float(replay_components(learner.actor, snap)[0][0])
    assert (after - before) * sign > 0


def test_checkpoint_only_at_block_boundaries(fake_freezer):
    learner = gated_learner(); snap, _, _ = snapshot('X', model=learner.actor)
    run_block(learner, [batch_from(snap, torch.ones(16))])
    assert not learner.commit_boundary()
    with pytest.raises(ValueError, match='block boundary'):
        learner.state_dict()
