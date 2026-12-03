"""Regression: opt-in fast R/T prefix critic (critic_fast.py) vs the reference prefix_training functions.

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
from oran_scheduler.rl.portfolio.rwt.learner import PhysicalUnitValue

torch.use_deterministic_algorithms(True)
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
WORK = Path(__file__).resolve().parents[2]
TEACHER_TREE = Path.home() / 'ORAN_RWT_Teacher_Optimization'
ALLOWED_CHANGED = {'src/oran_scheduler/rl/portfolio/rwt/learner.py', 'src/oran_scheduler/rl/portfolio/rwt/collection.py',
                   'tests/rl/test_rwt_teacher_fast.py'}   # scope sets widened for this tree
ALLOWED_NEW = {'src/oran_scheduler/rl/portfolio/critic_fast.py', 'src/oran_scheduler/rl/portfolio/rwt/cir_cache.py',
               'tests/rl/test_rt_critic_fast.py'}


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
        if k % 5 == 0:
            p.goal_depth[c, int(torch.randint(40, (1,), generator=g))] = .25
        out.append(p)
        if k % 4 == 0:
            out.append(out[-2].clone())                   # revisit an earlier prefix (cache hit path)
    return out


def _critic(device, seed=0):
    torch.manual_seed(seed)
    c = PhysicalUnitValue(conditioned=True).to(device)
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


def test_cir_cache_opt_in_semantics(monkeypatch):
    """Same LRU policy as TemporalRadio's 'if len(cache) > 12: popitem(last=False)', with a larger capacity."""
    from collections import OrderedDict
    from oran_scheduler.rl.portfolio.rwt import cir_cache as CC

    def run(cache, cap_check, n=40, hits=(3, 5, 30)):
        trace = []
        for i in range(n):
            if i in hits and (i - 1) in cache:
                cache.move_to_end(i - 1)
            cache[i] = i
            if len(cache) > cap_check:
                cache.popitem(last=False)
            trace.append(tuple(cache))
        return trace
    # LargeLRU with capacity 12 behaves exactly like the original OrderedDict + '> 12' eviction
    assert run(CC.LargeLRU(12), 12) == run(OrderedDict(), 12)
    # with capacity C it keeps exactly the C most recently used keys (radio code still calls popitem when len > 12)
    big = run(CC.LargeLRU(20), 12)
    assert big == run(OrderedDict(), 20)
    world = SimpleNamespace(radio=SimpleNamespace(cache=OrderedDict([(1, 'a'), (2, 'b')])))
    monkeypatch.delenv('ORAN_RT_CIR_CACHE', raising=False)
    assert type(CC.install(world).radio.cache) is OrderedDict          # default: original object untouched
    monkeypatch.setenv('ORAN_RT_CIR_CACHE', '768')
    c = CC.install(world).radio.cache
    assert isinstance(c, CC.LargeLRU) and c.capacity == 768 and list(c.items()) == [(1, 'a'), (2, 'b')]
    monkeypatch.setenv('ORAN_RT_CIR_CACHE', '8')
    with pytest.raises(ValueError):
        CC.install(world)
    # the protected original radio file is byte-identical to the frozen release
    import hashlib
    rel = 'src/oran_scheduler/simulator/phase4_temporal_radio.py'
    frozen = Path.home() / 'ORAN_RWT_15Cell_LongRun_20261119' / rel
    if frozen.exists():
        assert hashlib.sha256((WORK / rel).read_bytes()).digest() == hashlib.sha256(frozen.read_bytes()).digest()


def _tree(root):
    import hashlib
    out = {}
    for sub in ('src', 'tests', 'scripts', 'configs'):
        for p in (root / sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# Provenance check for the standalone optimization tree this file was developed in. The released repository
# merges the R/T, W and X trees, so the check only applies inside that original tree (opt in explicitly).
@pytest.mark.skipif(not TEACHER_TREE.exists() or os.environ.get('ORAN_CHECK_PROVENANCE') != '1',
                    reason='provenance check for the standalone R/T tree; set ORAN_CHECK_PROVENANCE=1')
def test_only_expected_files_changed_relative_to_teacher_tree():
    base, work = _tree(TEACHER_TREE), _tree(WORK)
    assert not (set(base) - set(work))
    assert {k for k in base if base[k] != work[k]} <= ALLOWED_CHANGED
    assert set(work) - set(base) == ALLOWED_NEW
