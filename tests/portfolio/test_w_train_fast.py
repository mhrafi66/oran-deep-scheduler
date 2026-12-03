"""Regression: opt-in exact W training accelerations (w_train_fast.py) vs the reference W actor / V-MPO code.

Run: PYTHONPATH=src:tests/rl:tests/portfolio:tests/simulator:scripts python -m pytest -q tests/portfolio/test_w_train_fast.py
"""
from __future__ import annotations
import copy

import pytest
import torch

from test_physical_bridge import fake_freezer  # noqa: F401  (fixture)
from test_w_physical_vmpo import recorded_w_cohort
from oran_scheduler.rl.portfolio import w_train_fast as WF, w_actor as WA, w_adaptive_vmpo as WAV
from oran_scheduler.rl.portfolio.w_adaptive_vmpo import WAdaptiveVMPOPrices, w_adaptive_vmpo_step
from oran_scheduler.rl.portfolio.w_physical_vmpo import make_w_physical_actor_batch

torch.use_deterministic_algorithms(True)
REF_LOGITS = WA.WWholeGroupActor.logits
REF_REPLAY = WAV._whole_world_replay_and_reference_kl


@pytest.fixture(autouse=True)
def _restore():
    yield
    WF.install('reference', 'reference')


def test_fast_logits_forward_and_grads_bitwise():
    from oran_scheduler.rl.phase6_r_actor import from_phase4
    from test_physical_bridge import fullpool
    torch.manual_seed(0); a = WA.WWholeGroupActor()
    for av in (1, 2, 3):
        obs = from_phase4(fullpool(available=av), (0, 2, 5))
        r = REF_LOGITS(a, obs); r.square().sum().backward(); g1 = [p.grad.clone() if p.grad is not None else None for p in a.parameters()]; a.zero_grad()
        f = WF.logits_exact_fast(a, obs); f.square().sum().backward(); g2 = [p.grad.clone() if p.grad is not None else None for p in a.parameters()]; a.zero_grad()
        assert torch.equal(r, f)
        assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(g1, g2))


def _setup(seed=456):
    torch.manual_seed(seed)
    actor = WA.WWholeGroupActor()
    trajectory = recorded_w_cohort(actor)
    reference = copy.deepcopy(actor).eval().requires_grad_(False)
    batch = make_w_physical_actor_batch(trajectory, torch.zeros(21, 43), allow_zero_baseline_diagnostic=True)
    prices = WAdaptiveVMPOPrices()
    opts = (torch.optim.Adam(actor.parameters(), lr=1e-4), torch.optim.Adam([prices.raw_eta], lr=2e-3),
            torch.optim.Adam([prices.raw_alpha], lr=2e-3))
    return actor, reference, batch, prices, opts


def _epochs(impl, epsilon=None, epochs=3, seed=456):
    WF.install(*impl)
    actor, reference, batch, prices, (aopt, eopt, kopt) = _setup(seed)
    if epsilon is not None:
        prices.epsilon_kl = epsilon
    out = []
    for _ in range(epochs):
        out.append(WAV.w_adaptive_vmpo_step(actor=actor, reference=reference, actor_optimizer=aopt, prices=prices,
                                            eta_optimizer=eopt, alpha_optimizer=kopt, batch=batch))
        if not out[-1].accepted:
            break
    return out, actor.state_dict(), aopt.state_dict()['state'], prices.state_dict(), eopt.state_dict()['state']


def _same_state(x, y):
    if isinstance(x, torch.Tensor):
        return torch.equal(x, y)
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_same_state(x[k], y[k]) for k in x)
    return x == y


@pytest.mark.parametrize('epsilon', [None, 1e-9])          # ordinary accepted updates / controlled rejection + rollback
def test_adaptive_vmpo_epochs_bitwise(fake_freezer, epsilon):
    ref = _epochs(('reference', 'reference'), epsilon)
    fast = _epochs(('exact_fast', 'cached'), epsilon)
    assert [r.accepted for r in ref[0]] == [r.accepted for r in fast[0]]
    if epsilon is not None:
        assert ref[0][0].accepted is False and ref[0][0].actor_changed_tensors == 0
    else:
        assert all(r.accepted for r in ref[0])
    assert ref[0] == fast[0]                                  # every reported number (KLs, eta/alpha, elites, losses)
    for x, y in zip(ref[1:], fast[1:]):
        assert _same_state(x, y)                              # actor weights, Adam moments, duals, eta optimizer


def test_cache_rebuilds_when_reference_changes(fake_freezer):
    WF.install('reference', 'cached')
    actor, reference, batch, prices, opts = _setup()
    WAV._whole_world_replay_and_reference_kl(actor, reference, batch)
    builds = WF.STATS['cache_builds']
    with torch.no_grad():
        next(reference.parameters()).add_(0.)                 # in-place op bumps the version counter
    WAV._whole_world_replay_and_reference_kl(actor, reference, batch)
    assert WF.STATS['cache_builds'] == builds + 1


def test_selector_default_and_invalid():
    assert WF.install('reference', 'reference') == ('reference', 'reference')
    assert WA.WWholeGroupActor.logits is REF_LOGITS and WAV._whole_world_replay_and_reference_kl is REF_REPLAY
    with pytest.raises(ValueError):
        WF.install('approximate', 'reference')
