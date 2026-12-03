"""X scientific acceptance v2 (scripts/scientific_phase4_x.py): every declared replicate is judged on its own.

Synthetic units carry only the fields the gate reads. The historical CUDA job-16852770 rows (zero greedy service with
Slurm COMPLETED 0:0) are reused as one collapsed replicate."""
import copy
import json
from pathlib import Path
import pytest
import scientific_phase4_x as gate

DATA = Path(__file__).parent / 'data' / 'x_cuda_16852770_rows.json'
ALL = gate.PILOT + gate.FRESH + gate.CONFIRMATION
REPS = ('b0', 'b1', 'b2')


def bindings(reps=REPS, *, accepted=3, change=0.5, resume_after=1, mu=True):
    return dict(replicates=list(reps), device='cpu', candidate_source='src', reference_source='src', initial_weights_sha256='w0',
                candidate={r: dict(checkpoint_sha256=f'ck{r}', weights_sha256=f'wc{r}', accepted_actor_updates=accepted,
                                   actor_parameter_change_l2=change) for r in reps},
                reference={r: dict(checkpoint_sha256=f'rk{r}', weights_sha256=f'wr{r}') for r in reps},
                resume_check=dict(exact=True, accepted_actor_updates=2, accepted_after_resume_point=resume_after),
                baselines={'SU-PF': 'x', 'MU-PF': dict(available=False, reason='not on this path')} if mu else {})


def unit(arm, seed, mode, offered, timely, assignments):
    if arm == 'initial':
        prov = ('src', 'ckb0', 'w0')
    elif arm == 'PF':
        prov = ('src', None, None)
    else:
        kind, r = arm.split('_')
        prov = ('src', ('ck' if kind == 'candidate' else 'rk') + r, ('wc' if kind == 'candidate' else 'wr') + r)
    return dict(seed=seed, mode=mode, source_sha256=prov[0], checkpoint_sha256=prov[1], weights_sha256=prov[2], device='cpu',
                weights='PF' if arm == 'PF' else 'trained',
                metrics=dict(offered_bytes=offered, timely_bytes=timely, failed_bytes=offered - timely, physical_ttis=16,
                             scheduled_user_rbg_assignments=assignments, offered_packets=offered // 128, timely_packets=timely // 128))


def matrix(reps=REPS, *, cand=None, init=20, ref=22, sampled=20, cand_sampled=None, seeds=ALL):
    cand = cand or {r: 26 for r in reps}
    u = {}
    for s in seeds:
        o = 128 * 80
        u[('initial', s, 'greedy')] = unit('initial', s, 'greedy', o, 128 * init, 900)
        u[('initial', s, 'sampled')] = unit('initial', s, 'sampled', o, 128 * sampled, 800)
        u[('PF', s, 'PF')] = unit('PF', s, 'PF', o, 128 * 8, 300)
        for r in reps:
            c = cand[r](s) if callable(cand[r]) else cand[r]
            u[(f'candidate_{r}', s, 'greedy')] = unit(f'candidate_{r}', s, 'greedy', o, 128 * c, 0 if c == 0 else 900)
            u[(f'candidate_{r}', s, 'sampled')] = unit(f'candidate_{r}', s, 'sampled', o, 128 * (cand_sampled or sampled), 800)
            u[(f'reference_{r}', s, 'greedy')] = unit(f'reference_{r}', s, 'greedy', o, 128 * ref, 900)
            u[(f'reference_{r}', s, 'sampled')] = unit(f'reference_{r}', s, 'sampled', o, 128 * sampled, 800)
    return u


def test_all_replicates_learning_passes_with_interval():
    r = gate.assess(matrix(cand={'b0': 25, 'b1': 26, 'b2': 28}), bindings())
    assert r['passed'] and r['verdict'] == 'PASS' and gate.exit_code(r) == 0
    assert r['classification'].startswith('proven learning')
    agg = r['aggregate']['pilot']['learning_greedy_pp']
    assert agg['n'] == 3 and agg['ci95'][0] < agg['mean'] < agg['ci95'][1] and agg['negative'] == 0


def test_unchanged_actor_fails_learning_and_update_checks():
    u = matrix(cand={r: 20 for r in REPS})          # candidate = initial delivery
    r = gate.assess(u, bindings(accepted=0, change=0.0))
    assert r['evidence_complete'] and not r['passed'] and gate.exit_code(r) == 3
    for rep in r['replicate_results'].values():
        assert not rep['checks']['R2_learning_gain_every_split'] and not rep['checks']['R5_accepted_actor_updates']
    assert r['classification'].startswith('stabilization only')


def test_improvement_without_accepted_update_is_not_learning():
    b = bindings(accepted=0, change=0.0)
    for r in REPS:
        b['candidate'][r]['weights_sha256'] = 'w0'
    u = matrix()
    for k, v in u.items():
        if k[0].startswith('candidate_'):
            v['weights_sha256'] = 'w0'
    r = gate.assess(u, b)
    assert not r['passed'] and not r['checks']['C4_every_replicate_passes']


def test_one_success_cannot_conceal_two_collapsed_replicates():
    u = matrix(cand={'b0': 35, 'b1': 0, 'b2': 0})
    r = gate.assess(u, bindings())
    assert r['evidence_complete'] and not r['passed'] and gate.exit_code(r) == 3
    assert r['replicate_results']['b0']['verdict'] == 'PASS'
    assert r['replicate_results']['b1']['zero_service_seeds'] == list(ALL)
    assert r['classification'].startswith('failure: trained greedy zero-service')


def test_historical_cuda_zero_service_replicate_fails():
    rows = [r for r in json.loads(DATA.read_text()) if r['arm'] == 'previous-candidate' and r['weights'] == 'trained'
            and r['mode'] == 'greedy' and r['seed'] in gate.PILOT + gate.FRESH]
    assert rows and all(r['scheduled_user_rbg_assignments'] == 0 for r in rows)   # Slurm COMPLETED 0:0, zero service
    u = matrix(reps=('b0',), seeds=gate.PILOT + gate.FRESH)
    for row in rows:
        m = u[('candidate_b0', row['seed'], 'greedy')]['metrics']
        m.update(timely_bytes=row['timely_bytes'], scheduled_user_rbg_assignments=0, failed_bytes=m['offered_bytes'] - row['timely_bytes'])
    r = gate.assess(u, bindings(reps=('b0',)), splits=(('pilot', gate.PILOT), ('fresh', gate.FRESH)))
    assert r['evidence_complete'] and not r['passed'] and gate.exit_code(r) == 3
    assert not r['replicate_results']['b0']['checks']['R1_greedy_service_every_seed']


def test_missing_declared_replicate_is_incomplete_not_a_smaller_sample():
    u = {k: v for k, v in matrix().items() if k[0] not in ('candidate_b2', 'reference_b2')}
    r = gate.assess(u, bindings())
    assert not r['evidence_complete'] and gate.exit_code(r) == 2
    assert r['verdict'] == 'FAIL: incomplete or mismatched evidence'


def test_partial_matrix_and_no_declared_replicates_fail_closed():
    u = matrix(); del u[('candidate_b1', gate.CONFIRMATION[0], 'sampled')]
    assert gate.exit_code(gate.assess(u, bindings())) == 2
    assert gate.exit_code(gate.assess(matrix(), dict(bindings(), replicates=[]))) == 2


def test_offered_demand_mismatch_and_binding_mismatch_fail_closed():
    u = matrix(); m = u[('reference_b0', gate.PILOT[0], 'greedy')]['metrics']
    m['offered_bytes'] += 128; m['failed_bytes'] += 128
    assert gate.exit_code(gate.assess(u, bindings())) == 2
    u = matrix(); u[('candidate_b1', gate.FRESH[0], 'greedy')]['weights_sha256'] = 'other'
    r = gate.assess(u, bindings())
    assert not r['checks']['C2_bindings'] and gate.exit_code(r) == 2


def test_sampled_degradation_and_resume_without_update_fail():
    r = gate.assess(matrix(cand_sampled=17), bindings())
    assert not r['passed'] and not r['replicate_results']['b0']['checks']['R4_sampled_not_degraded']
    r = gate.assess(matrix(), bindings(resume_after=0))
    assert not r['passed'] and not r['checks']['C5_exact_resume_with_accepted_update']
    r = gate.assess(matrix(), bindings(mu=False))
    assert not r['checks']['C6_baselines_reported']


def test_loss_on_confirmation_only_fails_that_replicate():
    conf = set(gate.CONFIRMATION)
    u = matrix(cand={'b0': 26, 'b1': lambda s: 18 if s in conf else 30, 'b2': 26})
    r = gate.assess(u, bindings())
    assert not r['passed'] and r['replicate_results']['b1']['negative_seeds']['confirmation'] == list(gate.CONFIRMATION)
    assert r['classification'].startswith('inconsistent')


def test_main_writes_acceptance_and_returns_exit_code(tmp_path):
    for (arm, s, m), v in matrix(cand={r: 20 for r in REPS}).items():
        p = tmp_path / 'units' / arm / f'{s}-{m}.json'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(v))
    (tmp_path / 'bindings.json').write_text(json.dumps(bindings(accepted=0, change=0.0)))
    assert gate.main(['--root', str(tmp_path), '--device', 'cpu']) == 3
    acc = json.loads((tmp_path / 'ACCEPTANCE.json').read_text())
    assert acc['verdict'] == 'FAIL: scientific criteria' and acc['schema'] == 'x-scientific-acceptance-v2'
