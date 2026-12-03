"""Regression (X tree): opt-in fast prefix critic (critic_fast.py) with X's XPhysicalPrefixValue vs the reference functions.

Run (needs tests/portfolio on PYTHONPATH for the frame helpers):
  PYTHONPATH=src:tests/rl:tests/portfolio:tests/simulator:scripts python -m pytest -q tests/rl/test_rt_critic_fast.py
"""
from __future__ import annotations
import copy, os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import os
import pytest
import torch

from oran_scheduler.rl.portfolio import critic_fast as CF, prefix_training as PT
from oran_scheduler.rl.portfolio.network_models import ConstructionPrefix, capture_public_frame
from oran_scheduler.rl.portfolio.x_integrated_value import XPhysicalPrefixValue

torch.use_deterministic_algorithms(True)
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
WORK = Path(__file__).resolve().parents[2]


def _frames(n):
    from test_w_value_critic import public_world
    return [capture_public_frame(public_world(t, second_ue=bool(t % 2))) for t in range(n)]


def _prefixes(n, seed):
    """Cell-major construction-like prefixes: each step changes one cell's slice (plus random extra variation)."""
    g = torch.Generator().manual_seed(seed)
    p = ConstructionPrefix.empty()
    out = [p.clone()]
    for k in range(n - 1):
        p = p.clone()
        c = int(torch.randint(21, (1,), generator=g))
        p.incidence[c, int(torch.randint(18, (1,), generator=g)), int(torch.randint(40, (1,), generator=g))] = True
        p.stopped[c, k % 18] = bool(k % 3 == 0)
        p.selected[c, int(torch.randint(40, (1,), generator=g))] = True
        p.position[c] = torch.rand(4, generator=g)
        u = int(torch.randint(40, (1,), generator=g))
        p.goal_depth[c, u] = .25 * (1 + k % 4); p.targeted[c, u] = True          # X goal depth / targeted goals
        out.append(p)
        if k % 4 == 0:
            out.append(out[-2].clone())                   # revisit an earlier prefix (cache hit path)
    return out


def _critic(device, seed=0):
    torch.manual_seed(seed)
    c = XPhysicalPrefixValue().to(device)
    with torch.no_grad():                                 # non-zero heads so every output carries gradient signal
        for h in (c.reward, c.ue_cost, c.classes):
            h[-1].weight.normal_(0, .05); h[-1].bias.normal_(0, .05)
    return c


@pytest.mark.parametrize('device', DEVICES)
def test_cached_prediction_is_bitwise_reference(device):
    critic = _critic(device).eval()
    frames = _frames(3)
    staged = [CF._Frame(f, device) for f in frames]
    with torch.no_grad():
        for t, f in enumerate(frames):
            for p in _prefixes(9, 100 + t):
                ref = critic(f.to(device), p.to(device))
                fast = CF._predict(critic, staged[t], p, device)
                assert ref.dtype == fast.dtype and torch.equal(ref, fast)
    assert CF.STATS['cell_reuses'] > 0


def _batch(frames, n_prefix=5):
    records = [SimpleNamespace(actors={}) for _ in frames]
    examples = tuple(SimpleNamespace(tti=t, prefix=p) for t in range(len(frames)) for p in _prefixes(n_prefix, 7 + t)[1:])
    g = torch.Generator().manual_seed(3)
    targets = torch.rand(len(frames), 21, 44, generator=g, dtype=torch.float64) * 1e-3
    return SimpleNamespace(trajectory=SimpleNamespace(records=records), frames=tuple(frames), examples=examples, targets=targets)


def _fit(fn, device, batch, epochs=2):
    critic = _critic(device, seed=1)
    opt = torch.optim.Adam(critic.parameters(), lr=2e-4)
    grads = []
    orig = torch.nn.utils.clip_grad_norm_

    def clip(params, *a, **k):
        params = list(params); grads.append([p.grad.detach().clone() for p in params]); return orig(params, *a, **k)
    torch.nn.utils.clip_grad_norm_ = clip
    try:
        rep = fn(critic, opt, batch, epochs=epochs)
    finally:
        torch.nn.utils.clip_grad_norm_ = orig
    return rep, grads, {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}, opt.state_dict()['state']


@pytest.mark.parametrize('device', DEVICES)
def test_fit_exact_mode_is_bitwise_and_shared_is_near_exact(device):
    batch = _batch(_frames(2))
    r_rep, r_g, r_w, r_opt = _fit(PT.fit_prefix_values, device, batch)
    e_rep, e_g, e_w, e_opt = _fit(CF.make_fit('exact'), device, batch)
    assert e_rep == r_rep and all(torch.equal(x, y) for gx, gy in zip(e_g, r_g) for x, y in zip(gx, gy))
    assert all(torch.equal(e_w[k], r_w[k]) for k in r_w)
    s_rep, s_g, s_w, s_opt = _fit(CF.make_fit('shared'), device, batch)
    assert s_rep[0]['loss'] == r_rep[0]['loss']                          # epoch-0 forward/losses bitwise
    num = sum(float((x - y).double().square().sum()) for x, y in zip(s_g[0], r_g[0]))
    den = sum(float(y.double().square().sum()) for y in r_g[0])
    assert (num / den) ** .5 < 1e-5                                       # summation-order level only
    # Weights: overall relative L2 tiny. Per tensor, |diff| <= 2*lr*steps: Adam normalises gradients, so a parameter whose
    # true gradient is zero (e.g. representation.pool_score.bias, which only shifts a softmax) moves by about lr per step
    # driven by rounding noise in BOTH runs; a different summation order changes that noise, not the model function.
    wn = sum(float((s_w[k] - r_w[k]).double().square().sum()) for k in r_w)
    wd = sum(float(r_w[k].double().square().sum()) for k in r_w)
    assert (wn / wd) ** .5 < 1e-5
    assert all(float((s_w[k] - r_w[k]).abs().max()) <= 2 * 2e-4 * 2 for k in r_w)
    assert len(s_rep) == len(r_rep) == 2                                  # optimizer-step schedule preserved


def test_selector_default_reference_and_invalid():
    assert CF.select(None) == (PT.freeze_prefix_batch, PT.fit_prefix_values)
    f, g = CF.select('shared'); assert f is CF.freeze_prefix_batch and g.mode == 'shared'
    with pytest.raises(ValueError):
        CF.select('approximate')


def test_unsupported_critic_falls_back_to_reference(monkeypatch):
    called = {}
    monkeypatch.setattr(PT, 'fit_prefix_values', lambda *a, **k: called.setdefault('ref', True))
    fit = CF.make_fit('shared')
    fit(torch.nn.Linear(2, 2), None, None)
    assert called.get('ref')


def test_x_critic_supported_and_scaled():
    c = XPhysicalPrefixValue()
    assert CF._supported(c) and CF._scale(c)


# Provenance check for the standalone optimization tree this file was developed in. The released repository
# merges the R/T, W and X trees, so the check only applies inside that original tree (opt in explicitly).
@pytest.mark.skipif(os.environ.get('ORAN_CHECK_PROVENANCE') != '1',
                    reason='provenance check for the standalone X tree; set ORAN_CHECK_PROVENANCE=1')
def test_only_expected_files_changed_relative_to_frozen_x():
    import hashlib
    frozen = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
    if not frozen.exists():
        pytest.skip('frozen X tree not present')
    def tree(root):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for sub in ('src', 'tests', 'scripts', 'configs')
                for p in (root / sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    base, work = tree(frozen), tree(WORK)
    assert not (set(base) - set(work))
    assert {k for k in base if base[k] != work[k]} <= {'src/oran_scheduler/rl/portfolio/integrated_training.py'}
    assert set(work) - set(base) == {'src/oran_scheduler/rl/portfolio/critic_fast.py', 'src/oran_scheduler/rl/portfolio/critic_graph.py',
                                    'src/oran_scheduler/rl/portfolio/x_replay_cache.py', 'tests/rl/test_x_critic_fast.py'}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need a GPU')
def test_graph_fit_bitwise_cuda():
    from oran_scheduler.rl.portfolio import critic_graph as CG
    CG._BANKS.clear()
    batch = _batch(_frames(3), n_prefix=6)
    r = _fit(PT.fit_prefix_values, 'cuda', batch, epochs=3)
    g = _fit(CG.fit_prefix_values, 'cuda', batch, epochs=3)
    assert g[0] == r[0]                                                                   # reports (loss, grad norm)
    assert all(torch.equal(x, y) for gs, rs in zip(g[1], r[1]) for x, y in zip(gs, rs))  # gradients before clipping
    assert all(torch.equal(g[2][k], r[2][k]) for k in r[2])                               # weights after 3 Adam steps
    assert all(torch.equal(g[3][k][kk], r[3][k][kk]) for k in r[3] for kk in r[3][k])     # Adam moments / steps
    assert CG.STATS['fallbacks'] == 0
