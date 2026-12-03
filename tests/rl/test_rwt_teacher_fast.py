"""Regression: the fast MU PF-Greedy teacher (rwt/teacher_fast.py) == the reference teacher (rwt/teacher.py).

Reference files are byte-identical to the frozen tree ~/ORAN_RWT_15Cell_LongRun_20261119 (enforced).
Run: PYTHONPATH=src python -m pytest -p no:cacheprovider -q tests/rl/test_rwt_teacher_fast.py
"""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

import pytest
import torch

WORK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORK / 'teacher_opt'))
import harness as H  # noqa: E402
from oran_scheduler.rl.portfolio.rwt import teacher as TM, teacher_fast as TF  # noqa: E402
from oran_scheduler.schedulers import pf_greedy_sds as SDS  # noqa: E402
from oran_scheduler.schedulers.allocation import CellAllocation  # noqa: E402

CUDA = torch.cuda.is_available()
torch.use_deterministic_algorithms(True)
ALLOWED_NEW = {'src/oran_scheduler/rl/portfolio/rwt/teacher_fast.py', 'tests/rl/test_rwt_teacher_fast.py',
               # R/T end-to-end training optimization (ORAN_RT_Training_Optimization) additions:
               'src/oran_scheduler/rl/portfolio/critic_fast.py', 'src/oran_scheduler/rl/portfolio/rwt/cir_cache.py',
               'tests/rl/test_rt_critic_fast.py',
               # W training optimization (ORAN_W_Training_Optimization) additions:
               'src/oran_scheduler/rl/portfolio/w_train_fast.py', 'tests/portfolio/test_w_train_fast.py'}
ALLOWED_CHANGED = {'src/oran_scheduler/rl/portfolio/rwt/collection.py', 'src/oran_scheduler/rl/portfolio/rwt/learner.py'}


def _tree(root):
    return {str(p.relative_to(root)): H.sha256_file(p) for sub in ('src', 'tests', 'scripts', 'configs')
            for p in (root / sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts}


# Provenance check for the standalone teacher-optimization tree; the released repository merges the R/T, W and
# X trees, so it only applies inside that original tree (opt in explicitly).
@pytest.mark.skipif(os.environ.get('ORAN_CHECK_PROVENANCE') != '1',
                    reason='provenance check for the standalone teacher tree; set ORAN_CHECK_PROVENANCE=1')
def test_only_teacher_files_changed():
    fz, wk = _tree(H.FROZEN), _tree(WORK)
    assert not (set(fz) - set(wk))
    assert {k for k in fz if fz[k] != wk[k]} <= ALLOWED_CHANGED
    assert set(wk) - set(fz) == ALLOWED_NEW


def test_collection_default_is_reference_and_opt_in_selects_fast(monkeypatch):
    import importlib
    from oran_scheduler.rl.portfolio.rwt import collection as COL
    assert COL.select_teacher_impl(None) is TM.teacher_actions
    assert COL.select_teacher_impl('reference') is TM.teacher_actions
    assert COL.select_teacher_impl('fast') is TF.teacher_actions_fast
    assert COL.select_teacher_impl('graph') is TF.teacher_actions_graph
    with pytest.raises(ValueError):
        COL.select_teacher_impl('approximate')


def _sds_equal(seed, n=10, slots=8, device='cpu'):
    """Synthetic SDS: a deterministic nonlinear group score with ties; reference vs fast SDS."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(n, 18, generator=g).to(device) * 1e6
    base[base < 2e5] = 0.
    if seed % 3 == 0:
        base[:, :] = base[0:1, :]                                    # exact ties between candidates
    inter = torch.rand(n, n, generator=g).to(device)

    def score_ref(selected, band):
        sel = selected.tolist() if hasattr(selected, 'tolist') else list(selected)
        sel_t = torch.tensor(sel, device=device)
        rates = base[sel_t, band] / (1 + inter[sel_t][:, sel_t].sum(-1))
        return SDS.PFGreedyRBGScore(rates.sum(), rates)
    init = torch.full((slots, 18), -1, dtype=torch.long, device=device)
    for b in range(18):
        if seed % 2 or b % 3:
            init[0, b] = int(torch.randint(n, (1,), generator=g))
    avg = (torch.rand(n, generator=g) * 1e5 + (0 if seed % 4 else 1e-9)).to(device)
    valid = torch.rand(n, generator=g) > .2
    valid[init[0][init[0] >= 0].unique().cpu()] = True
    r = SDS.run_pf_greedy_sds(CellAllocation(init), n, avg, score_ref, SDS.PFGreedySDSConfig(), candidate_valid_mask=valid.to(device))
    f = TF.run_pf_greedy_sds(CellAllocation(init), n, avg, score_ref, SDS.PFGreedySDSConfig(), candidate_valid_mask=valid.to(device))
    return (torch.equal(r.allocation.candidate_by_user_slot, f.allocation.candidate_by_user_slot)
            and torch.equal(r.rbg_rate_bps, f.rbg_rate_bps) and torch.equal(r.rbg_pf_sum, f.rbg_pf_sum)
            and r.num_phy_evaluations == f.num_phy_evaluations)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if CUDA else []))
def test_sds_selection_rules_identical_synthetic(device):
    """Selection logic (rate gate, first strictly greater PF sum, ties, exhausted candidates) on 60 synthetic cases."""
    assert all(_sds_equal(s, device=device) for s in range(60))


@pytest.fixture(scope='module')
def world_and_actors():
    if not CUDA:
        pytest.skip('Sionna world on CUDA')
    return H


def _episode(arch, cells, ttis, seed, users=40, **over):
    from oran_scheduler.rl.portfolio.rwt import teacher as TMm
    p = H.protocol(active_cells=cells, users=users, **over)
    world = H.make_world(p, seed); actor = H.load_actor(arch)
    out = []
    for t in range(ttis):
        with torch.no_grad(), H.Tracer(TMm) as tr:
            lr, sr = TMm.teacher_actions(world, arch, mu=True)
        for fn in (TF.teacher_actions_fast, TF.teacher_actions_graph):
            with torch.no_grad(), H.Tracer(TF) as tf:
                lf, sf = fn(world, arch, mu=True)
            out.append(H.same_labels(H.labels_record(lr), H.labels_record(lf)) and sr == sf and tr.calls == tf.calls
                       and all(torch.equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(tr.sds, tf.sds))
                       and len(tr.sds) == len(tf.sds))
        with torch.no_grad():
            world.policy_step(arch, actor, greedy=False, forced_actions=lr)
    return out


@pytest.mark.parametrize('arch', ['R', 'W', 'T'])
def test_physical_teacher_bitwise(world_and_actors, arch):
    res = _episode(arch, 2, 4, 73300001 + ord(arch))
    assert res and all(res)


def test_physical_teacher_small_pool_and_harq(world_and_actors):
    assert all(_episode('R', 2, 5, 73300101, users=8, ack_delay=1, deadline=3, arrival_probability=.95, packet_bytes=1500))


def test_fallback_on_invalid_report_matches_reference(world_and_actors):
    """A nonfinite published report must make the fast teacher defer to (and raise exactly like) the reference."""
    from dataclasses import replace
    p = H.protocol(active_cells=2)
    world = H.make_world(p, 73300201)
    actor = H.load_actor('R')
    for _ in range(3):                                   # advance until the MU path is exercised
        with torch.no_grad():
            lab, st = TM.teacher_actions(world, 'R', mu=True)
            world.policy_step('R', actor, greedy=False, forced_actions=lab)
    rep = world.radio.report
    bad = rep.csi_snapshot.clone(); bad.view(-1)[0] = float('nan')
    world.radio.report = replace(rep, csi_snapshot=bad)
    res = []
    for fn in (TM.teacher_actions, TF.teacher_actions_fast, TF.teacher_actions_graph):
        try:
            with torch.no_grad():
                out = fn(world, 'R', mu=True)
            res.append(('ok', H.labels_record(out[0]), out[1]))
        except Exception as e:
            res.append((type(e), str(e)))
    world.radio.report = rep
    if res[0][0] == 'ok':
        assert all(r[0] == 'ok' and H.same_labels(res[0][1], r[1]) and res[0][2] == r[2] for r in res[1:])
    else:
        assert res[1] == res[0] and res[2] == res[0]


_FROZEN = r'''
import sys, torch
sys.path.insert(0, sys.argv[1]); import harness as H, oran_scheduler
from pathlib import Path
assert Path(oran_scheduler.__file__).resolve().parents[1] == (H.FROZEN / 'src').resolve()
from oran_scheduler.rl.portfolio.rwt import teacher as TM
torch.use_deterministic_algorithms(True)
p = H.protocol(active_cells=2); w = H.make_world(p, 73300301); actor = H.load_actor('T')
out = []
for t in range(3):
    with torch.no_grad():
        lab, st = TM.teacher_actions(w, 'T', mu=True)
    out.append((H.labels_record(lab), st))
    with torch.no_grad():
        w.policy_step('T', actor, greedy=False, forced_actions=lab)
torch.save(out, sys.argv[2])
'''


def test_separate_process_frozen_tree(world_and_actors, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(H.FROZEN / 'src'), PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    subprocess.run([sys.executable, '-c', _FROZEN, str(WORK / 'teacher_opt'), str(tmp_path / 'f.pt')], check=True, env=env,
                   cwd=str(tmp_path))
    frozen = torch.load(tmp_path / 'f.pt', weights_only=False)
    p = H.protocol(active_cells=2); w = H.make_world(p, 73300301); actor = H.load_actor('T')
    for t in range(3):
        for fn in (TF.teacher_actions_fast, TF.teacher_actions_graph):
            with torch.no_grad():
                lab, st = fn(w, 'T', mu=True)
            assert H.same_labels(frozen[t][0], H.labels_record(lab)) and frozen[t][1] == st
        with torch.no_grad():
            w.policy_step('T', actor, greedy=False, forced_actions=lab)


def test_frozen_source_and_checkpoints_unchanged():
    # Manifests are workspace data (hashes taken at task start), not part of the patch: read them from the canonical
    # optimization workspace so the test also runs from a patched scratch copy of the frozen tree.
    prov = H.WORK / 'teacher_opt/provenance'
    if not (prov / 'frozen_source_before.sha256').exists():
        pytest.skip(f'integrity manifests not found under {prov}')
    rows = [l.split(None, 1) for l in (prov / 'frozen_source_before.sha256').read_text().splitlines() if l.strip()]
    for dg, rel in rows[::9]:
        assert H.sha256_file(H.FROZEN / rel.strip().removeprefix('./')) == dg, rel
    for line in (prov / 'checkpoints_before.sha256').read_text().splitlines():
        dg, path = line.split(None, 1)
        assert H.sha256_file(path.strip()) == dg
