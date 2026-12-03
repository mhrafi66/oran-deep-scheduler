#!/usr/bin/env python3
"""[v1, retained for the 2026-11-20 evidence; superseded by scientific_phase4_x.py v2] Fail-closed scientific acceptance for Architecture X on matched physical evaluation units.

A Slurm or process exit status of zero is never evidence of a working scheduler. This gate reads one JSON unit per
(arm, seed, mode) produced by scripts/x_eval_unit.py, checks provenance bindings, offered-packet identity and ledger
closure, and then applies the scientific criteria below. It writes ACCEPTANCE.json in all cases (evidence is never
erased) and exits 0 only on PASS, 3 on scientific FAIL, 2 on missing or mismatched evidence.

Arms: initial (pre-training actor stored in the candidate checkpoint), candidate (repaired trained), reference
(previous trained, its own source and checkpoint), PF (unchanged SU-PF on the same world).
Criteria (thresholds in THRESHOLDS; all must hold):
  C1 complete matrix: every arm x seed x {greedy, sampled} (PF once per seed), physical_ttis 16, no duplicate units;
  C2 bindings: source, checkpoint, weights and device of every unit match bindings.json; runtime deterministic on CUDA;
  C3 packet identity: offered bytes/packets equal across all arms of a seed; timely + failed = offered;
  C4 service: candidate trained GREEDY has >= 1 UE-RBG assignment and >= 1 timely byte on EVERY seed;
  C5 learning: paired mean candidate-minus-initial GREEDY timely-packet fraction > 0 on the pilot split AND on the
     predeclared confirmation split (historical fresh seeds are reported separately and also must be > 0);
  C6 no regression against the previous trained policy: paired mean candidate-minus-reference greedy >= 0 per split;
  C7 sampled: paired mean candidate-minus-initial SAMPLED >= -THRESHOLDS['max_sampled_loss_pp'] per split;
  C8 exact checkpoint resume recorded for the candidate run (bindings.resume_check.exact is True).
"""
import argparse
import json
import sys
from pathlib import Path

PILOT = (22490017, 22491026, 22492035, 22493044)
FRESH = (23590019, 23591028)
CONFIRMATION = (24690017, 24691026)          # predeclared 2026-11-20 before the repair decision (TRACKER.md)
ARMS = ('initial', 'candidate', 'reference')
THRESHOLDS = dict(min_trained_greedy_assignments=1, min_trained_greedy_timely_bytes=1, min_learning_gain_pp=0.,
                  min_gain_vs_reference_pp=0., max_sampled_loss_pp=2.0, physical_ttis=16)


def load_units(root):
    units, errors = {}, []
    for path in sorted((Path(root) / 'units').glob('*/*.json')):
        if path.name.endswith('.trace.jsonl.gz'):
            continue
        try:
            u = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            errors.append(f'unreadable unit {path}: {exc}'); continue
        arm = path.parent.name
        key = (arm, u.get('seed'), u.get('mode'))
        if key in units:
            errors.append(f'duplicate unit {key}')
        units[key] = u
    return units, errors


def assess(units, bindings, *, pilot=PILOT, fresh=FRESH, confirmation=CONFIRMATION, required_device=None):
    report = dict(schema='x-scientific-acceptance-v1', thresholds=THRESHOLDS, splits=dict(pilot=list(pilot),
                  fresh=list(fresh), confirmation=list(confirmation)), checks={}, errors=[], seeds={})
    err = report['errors']
    seeds = tuple(pilot) + tuple(fresh) + tuple(confirmation)
    device = required_device or bindings.get('device')
    expect = dict(initial=(bindings.get('candidate_source'), bindings.get('candidate_checkpoint_sha256'), bindings.get('initial_weights_sha256')),
                  candidate=(bindings.get('candidate_source'), bindings.get('candidate_checkpoint_sha256'), bindings.get('candidate_weights_sha256')),
                  reference=(bindings.get('reference_source'), bindings.get('reference_checkpoint_sha256'), bindings.get('reference_weights_sha256')))
    complete = binding_ok = identity_ok = service_ok = True
    frac = {}
    for seed in seeds:
        row = dict(errors=[]); report['seeds'][str(seed)] = row
        needed = [(a, seed, m) for a in ARMS for m in ('greedy', 'sampled')] + [('PF', seed, 'PF')]
        missing = [k for k in needed if k not in units]
        if missing:
            complete = False; row['errors'].append(f'missing units {missing}'); continue
        offered = set()
        for key in needed:
            u = units[key]; m = u.get('metrics', {})
            try:
                if m['physical_ttis'] != THRESHOLDS['physical_ttis']:
                    raise ValueError('physical TTI count')
                if any(type(m[k]) is not int or m[k] < 0 for k in ('offered_bytes', 'timely_bytes', 'failed_bytes',
                                                                      'scheduled_user_rbg_assignments')):
                    raise ValueError('nonnegative integer counts required')
                if m['timely_bytes'] + m['failed_bytes'] != m['offered_bytes'] or m['offered_bytes'] <= 0:
                    raise ValueError('ledger does not close')
            except (KeyError, ValueError, TypeError) as exc:
                identity_ok = False; row['errors'].append(f'{key}: {exc}'); continue
            offered.add((m['offered_bytes'], m.get('offered_packets')))
            if key[0] in expect:
                src, ck, w = expect[key[0]]
                if (None in (src, ck, w) or u.get('source_sha256') != src or u.get('checkpoint_sha256') != ck
                        or u.get('weights_sha256') != w or (device is not None and u.get('device') != device)):
                    binding_ok = False; row['errors'].append(f'{key}: source/checkpoint/weights/device binding mismatch')
            if device == 'cuda:0':
                rt = u.get('runtime') or {}
                if not rt.get('cuda') or not rt.get('deterministic'):
                    binding_ok = False; row['errors'].append(f'{key}: missing deterministic CUDA runtime')
        if len(offered) != 1:
            identity_ok = False; row['errors'].append(f'offered demand differs across arms: {sorted(offered)}'); continue
        total = next(iter(offered))[0]
        g = units[('candidate', seed, 'greedy')]['metrics']
        if g['scheduled_user_rbg_assignments'] < THRESHOLDS['min_trained_greedy_assignments']:
            service_ok = False; row['errors'].append('zero trained greedy assignments')
        if g['timely_bytes'] < THRESHOLDS['min_trained_greedy_timely_bytes']:
            service_ok = False; row['errors'].append('zero trained greedy timely bytes')
        for arm in ARMS + ('PF',):
            for mode in (('PF',) if arm == 'PF' else ('greedy', 'sampled')):
                m = units[(arm, seed, mode)]['metrics']
                frac[(arm, seed, mode)] = 100. * m['timely_bytes'] / total
                row[f'{arm}-{mode}'] = dict(timely_packets=m.get('timely_packets'), offered_packets=m.get('offered_packets'),
                                            assignments=m['scheduled_user_rbg_assignments'], timely_pct=frac[(arm, seed, mode)],
                                            stop=units[(arm, seed, mode)].get('stop'))
    checks = report['checks']
    checks['C1_complete_matrix'] = complete
    checks['C2_bindings'] = binding_ok
    checks['C3_packet_identity'] = identity_ok
    checks['C4_trained_greedy_service_every_seed'] = service_ok and complete
    gains = {}
    for split, ss in (('pilot', pilot), ('fresh', fresh), ('confirmation', confirmation)):
        if not ss or not all(all((a, s, m) in frac for a in ARMS for m in ('greedy', 'sampled')) for s in ss):
            gains[split] = None; continue
        mean = lambda a, b, m: sum(frac[(a, s, m)] - frac[(b, s, m)] for s in ss) / len(ss)
        gains[split] = dict(learning_greedy_pp=mean('candidate', 'initial', 'greedy'),
                            vs_reference_greedy_pp=mean('candidate', 'reference', 'greedy'),
                            learning_sampled_pp=mean('candidate', 'initial', 'sampled'),
                            reference_learning_greedy_pp=mean('reference', 'initial', 'greedy'),
                            per_seed_learning_greedy_pp={str(s): frac[('candidate', s, 'greedy')] - frac[('initial', s, 'greedy')] for s in ss})
    report['gains'] = gains
    learn_splits = [name for name, ss in (('pilot', pilot), ('fresh', fresh), ('confirmation', confirmation)) if ss]
    checks['C5_learning_gain'] = bool(learn_splits) and all(
        gains[s] is not None and gains[s]['learning_greedy_pp'] > THRESHOLDS['min_learning_gain_pp'] for s in learn_splits)
    checks['C6_no_loss_vs_reference'] = bool(learn_splits) and all(
        gains[s] is not None and gains[s]['vs_reference_greedy_pp'] >= THRESHOLDS['min_gain_vs_reference_pp'] for s in learn_splits)
    checks['C7_sampled_not_degraded'] = bool(learn_splits) and all(
        gains[s] is not None and gains[s]['learning_sampled_pp'] >= -THRESHOLDS['max_sampled_loss_pp'] for s in learn_splits)
    checks['C8_exact_resume'] = (bindings.get('resume_check') or {}).get('exact') is True
    for name, ok in checks.items():
        if not ok:
            err.append(f'{name} failed')
    report['evidence_complete'] = complete and binding_ok and identity_ok
    report['passed'] = all(checks.values())
    report['verdict'] = ('PASS' if report['passed'] else
                         'FAIL: incomplete or mismatched evidence' if not report['evidence_complete'] else 'FAIL: scientific criteria')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--device', choices=('cpu', 'cuda:0'))
    a = ap.parse_args()
    units, errors = load_units(a.root)
    try:
        bindings = json.loads((a.root / 'bindings.json').read_text())
    except (OSError, ValueError) as exc:
        bindings = {}; errors.append(f'bindings.json: {exc}')
    report = assess(units, bindings, required_device=a.device)
    report['errors'] = errors + report['errors']
    if errors:
        report['passed'] = False; report['evidence_complete'] = False; report['verdict'] = 'FAIL: incomplete or mismatched evidence'
    report['qualification'] = 'CUDA acceptance' if a.device == 'cuda:0' else 'CPU diagnostic only (not CUDA evidence)'
    (a.root / 'ACCEPTANCE.json').write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(dict(verdict=report['verdict'], checks=report['checks'], gains=report['gains']), indent=1, default=str))
    return 0 if report['passed'] else (2 if not report['evidence_complete'] else 3)


if __name__ == '__main__':
    sys.exit(main())
