"""Fail-closed X scientific acceptance (scripts/scientific_phase4_x.py).

The historical rows come from the CUDA job 16852770 transcript (EVIDENCE/cuda-16852770.json, copied unchanged). The
provenance fields added below are test scaffolding so that the ONLY failing criterion is the scientific one."""
import copy
import json
from pathlib import Path
import pytest
import scientific_phase4_x_v1 as gate

DATA = Path(__file__).parent / 'data' / 'x_cuda_16852770_rows.json'
B = dict(candidate_source='cand', reference_source='ref', candidate_checkpoint_sha256='ckc', reference_checkpoint_sha256='ckr',
         initial_weights_sha256='w0', candidate_weights_sha256='wc', reference_weights_sha256='wr', device='cpu',
         resume_check=dict(exact=True))
PROV = dict(initial=('cand', 'ckc', 'w0'), candidate=('cand', 'ckc', 'wc'), reference=('ref', 'ckr', 'wr'))


def unit(arm, seed, mode, offered, timely, assignments):
    src, ck, w = PROV.get(arm, (None, None, None))
    return dict(seed=seed, mode=mode, source_sha256=src, checkpoint_sha256=ck, weights_sha256=w, device='cpu',
                metrics=dict(offered_bytes=offered, timely_bytes=timely, failed_bytes=offered - timely, physical_ttis=16,
                             scheduled_user_rbg_assignments=assignments, offered_packets=offered // 128,
                             timely_packets=timely // 128))


def synthetic(seeds, *, cand=30, init=20, ref=25, sampled=20):
    u = {}
    for s in seeds:
        o = 128 * 80
        for arm, t in (('initial', init), ('candidate', cand), ('reference', ref)):
            u[(arm, s, 'greedy')] = unit(arm, s, 'greedy', o, 128 * t, 900)
            u[(arm, s, 'sampled')] = unit(arm, s, 'sampled', o, 128 * sampled, 800)
        u[('PF', s, 'PF')] = unit('PF', s, 'PF', o, 128 * 8, 300)
    return u


ALL = gate.PILOT + gate.FRESH + gate.CONFIRMATION


def test_complete_improving_matrix_passes():
    r = gate.assess(synthetic(ALL), B)
    assert r['passed'] and r['verdict'] == 'PASS' and all(r['checks'].values())


def test_historical_cuda_zero_service_is_a_scientific_fail_despite_slurm_exit_zero():
    rows = json.loads(DATA.read_text())
    arms = {('previous-candidate', 'trained'): 'candidate', ('historical', 'trained'): 'reference',
            ('previous-candidate', 'initial'): 'initial'}
    u = {}
    for r in rows:
        arm = arms.get((r['arm'], r['weights']))
        if arm:
            u[(arm, r['seed'], r['mode'])] = unit(arm, r['seed'], r['mode'], r['offered_bytes'], r['timely_bytes'],
                                                  r['scheduled_user_rbg_assignments'])
    for s in gate.PILOT + gate.FRESH:
        o = u[('candidate', s, 'greedy')]['metrics']['offered_bytes']
        u[('PF', s, 'PF')] = unit('PF', s, 'PF', o, 0, 0)
        assert u[('candidate', s, 'greedy')]['metrics']['scheduled_user_rbg_assignments'] == 0
    r = gate.assess(u, B, confirmation=())
    assert r['evidence_complete'] and not r['passed'] and r['verdict'] == 'FAIL: scientific criteria'
    assert not r['checks']['C4_trained_greedy_service_every_seed'] and not r['checks']['C5_learning_gain']
    assert all('zero trained greedy assignments' in r['seeds'][str(s)]['errors'] for s in gate.PILOT + gate.FRESH)


@pytest.mark.parametrize('fault,category', [
    ('missing', 'incomplete'), ('offered', 'incomplete'), ('binding', 'incomplete'), ('ledger', 'incomplete'),
    ('ttis', 'incomplete'), ('zero_one_seed', 'scientific'), ('no_learning_confirmation', 'scientific'),
    ('sampled_loss', 'scientific'), ('worse_than_reference', 'scientific'), ('no_resume', 'scientific'),
    ('cuda_without_runtime', 'incomplete')])
def test_any_fault_fails_closed(fault, category):
    u = synthetic(ALL); b = copy.deepcopy(B); device = None
    s0 = gate.CONFIRMATION[0]
    if fault == 'missing': u.pop(('reference', s0, 'sampled'))
    if fault == 'offered': u[('PF', s0, 'PF')]['metrics'].update(offered_bytes=128 * 81, failed_bytes=128 * 73)
    if fault == 'binding': u[('candidate', s0, 'greedy')]['checkpoint_sha256'] = 'stale'
    if fault == 'ledger': u[('initial', s0, 'greedy')]['metrics']['failed_bytes'] += 1
    if fault == 'ttis': u[('initial', s0, 'greedy')]['metrics']['physical_ttis'] = 15
    if fault == 'zero_one_seed': u[('candidate', s0, 'greedy')]['metrics'].update(scheduled_user_rbg_assignments=0)
    if fault == 'no_learning_confirmation':
        for s in gate.CONFIRMATION:
            u[('candidate', s, 'greedy')]['metrics'].update(timely_bytes=128 * 19, failed_bytes=128 * 61)
    if fault == 'sampled_loss':
        for s in gate.PILOT:
            u[('candidate', s, 'sampled')]['metrics'].update(timely_bytes=128 * 17, failed_bytes=128 * 63)
    if fault == 'worse_than_reference':
        u = synthetic(ALL, cand=22, ref=25)
    if fault == 'no_resume': b['resume_check'] = dict(exact=False)
    if fault == 'cuda_without_runtime':
        device = 'cuda:0'
        for x in u.values(): x['device'] = 'cuda:0'
        b['device'] = 'cuda:0'
    r = gate.assess(u, b, required_device=device)
    assert not r['passed']
    assert r['verdict'] == ('FAIL: incomplete or mismatched evidence' if category == 'incomplete' else 'FAIL: scientific criteria')


def test_cli_writes_acceptance_and_exit_codes(tmp_path):
    root = tmp_path / 'run'
    for (arm, s, m), x in synthetic(ALL, cand=20).items():
        p = root / 'units' / arm / f'{s}-{m}.json'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x))
    (root / 'bindings.json').write_text(json.dumps(B))
    import sys
    sys.argv = ['scientific_phase4_x.py', '--root', str(root)]
    assert gate.main() == 3                                   # complete evidence, no learning gain
    report = json.loads((root / 'ACCEPTANCE.json').read_text())
    assert report['verdict'] == 'FAIL: scientific criteria' and report['evidence_complete']
    (root / 'bindings.json').unlink()
    assert gate.main() == 2
