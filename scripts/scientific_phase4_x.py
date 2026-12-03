#!/usr/bin/env python3
"""Fail-closed scientific acceptance for Architecture X, v2: every training replicate is judged on its own.

A Slurm or process exit status of zero is never evidence of a working scheduler. This gate reads one JSON unit per
(arm, seed, mode) written by scripts/x_eval_unit.py:

    <root>/units/<arm>/<seed>-<mode>.json    arm in: initial, PF, candidate_<rep>, reference_<rep>

and <root>/bindings.json written by chpc_x/make_bindings.py. Replicates are DECLARED in bindings.json ("replicates");
a declared replicate without its units is missing evidence, never a smaller sample. The gate writes ACCEPTANCE.json in
every case (evidence is never erased) and exits 0 only on PASS, 3 on scientific FAIL and 2 on missing or mismatched
evidence.

Evidence checks (whole matrix):
  C1 complete matrix: initial, PF and every declared candidate/reference replicate on every seed of every split, in
     greedy and sampled modes (PF once per seed), 16 physical TTIs, no duplicate or unreadable unit;
  C2 bindings: source, checkpoint, weights and device of every unit (PF: source and device) match bindings.json;
     deterministic CUDA runtime on CUDA;
  C3 packet identity: offered bytes and packets are equal across ALL arms and replicates of a seed; every ledger closes
     (timely + failed = offered > 0).
Per-replicate scientific checks (each declared candidate replicate r):
  R1 service: greedy has >= 1 UE-RBG assignment and >= 1 timely byte on EVERY seed;
  R2 learning: paired mean (candidate_r - initial) GREEDY timely-byte percentage > 0 on the pilot, the historical fresh
     and the predeclared confirmation split, each separately;
  R3 no loss against the replicate-matched previous learner: paired mean (candidate_r - reference_r) greedy >= 0 per
     split;
  R4 sampled delivery: paired mean (candidate_r - initial) SAMPLED >= -max_sampled_loss_pp per split;
  R5 real updates: >= 1 accepted actor update, a recorded actor parameter change > 0 and trained weights that differ
     from the initial weights. An unchanged actor therefore fails, whatever its delivery.
Whole-run checks:
  C4 every declared replicate passes R1-R5 (one successful replicate cannot conceal collapsed ones);
  C5 exact checkpoint continuation of an interrupted candidate run with >= 1 accepted actor update in the cohorts
     recollected after the restored checkpoint (bindings.resume_check: exact True, accepted_after_resume_point >= 1);
  C6 baselines reported: SU-PF units present for every seed and the MU-PF status declared in bindings.baselines.
Replicate means, standard deviations and two-sided 95% t-intervals over replicates (R >= 3) are reported per split; they
describe the spread and are not an additional pass condition.
"""
import argparse
import json
import math
import sys
from pathlib import Path

PILOT = (22490017, 22491026, 22492035, 22493044)
FRESH = (23590019, 23591028)
CONFIRMATION = (24690017, 24691026)          # predeclared 2026-11-20 before any repair decision (x_repair/TRACKER.md)
SPLITS = (('pilot', PILOT), ('fresh', FRESH), ('confirmation', CONFIRMATION))
THRESHOLDS = dict(min_trained_greedy_assignments=1, min_trained_greedy_timely_bytes=1, min_learning_gain_pp=0.,
                  min_gain_vs_reference_pp=0., max_sampled_loss_pp=2.0, physical_ttis=16, min_accepted_actor_updates=1,
                  min_actor_parameter_change_l2=0.)
# Two-sided 95% Student t quantiles by degrees of freedom (replicates - 1).
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
EXIT = dict(PASS=0, INCOMPLETE=2, SCIENTIFIC=3)


def load_units(root):
    units, errors = {}, []
    for path in sorted((Path(root) / 'units').glob('*/*.json')):
        try:
            u = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            errors.append(f'unreadable unit {path}: {exc}')
            continue
        key = (path.parent.name, u.get('seed'), u.get('mode'))
        if key in units:
            errors.append(f'duplicate unit {key}')
        units[key] = u
    return units, errors


def interval(values):
    n = len(values)
    if not n:
        return None
    mean = sum(values) / n
    out = dict(n=n, mean=mean, min=min(values), max=max(values), negative=sum(v <= 0 for v in values))
    if n >= 2:
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
        out['sd'] = sd
        if n >= 3:
            half = T975.get(n - 1, 1.96) * sd / math.sqrt(n)
            out['ci95'] = [mean - half, mean + half]
    return out


def _metrics_ok(m):
    if m.get('physical_ttis') != THRESHOLDS['physical_ttis']:
        raise ValueError('physical TTI count')
    for k in ('offered_bytes', 'timely_bytes', 'failed_bytes', 'scheduled_user_rbg_assignments'):
        if type(m.get(k)) is not int or m[k] < 0:
            raise ValueError(f'{k}: nonnegative integer required')
    if m['timely_bytes'] + m['failed_bytes'] != m['offered_bytes'] or m['offered_bytes'] <= 0:
        raise ValueError('ledger does not close')


def assess(units, bindings, *, splits=SPLITS, required_device=None):
    reps = [str(r) for r in (bindings.get('replicates') or [])]
    report = dict(schema='x-scientific-acceptance-v2', thresholds=THRESHOLDS, replicates=reps,
                  splits={n: list(s) for n, s in splits}, checks={}, errors=[], seeds={}, replicate_results={})
    err = report['errors']
    device = required_device or bindings.get('device')
    if not reps:
        err.append('bindings declare no candidate replicates')
    cand = bindings.get('candidate') or {}
    ref = bindings.get('reference') or {}
    expect = {'initial': (bindings.get('candidate_source'), None, bindings.get('initial_weights_sha256'))}
    for r in reps:
        c, f = cand.get(r) or {}, ref.get(r) or {}
        expect[f'candidate_{r}'] = (bindings.get('candidate_source'), c.get('checkpoint_sha256'), c.get('weights_sha256'))
        expect[f'reference_{r}'] = (bindings.get('reference_source'), f.get('checkpoint_sha256'), f.get('weights_sha256'))
    model_arms = ['initial'] + [f'{a}_{r}' for r in reps for a in ('candidate', 'reference')]
    seeds = [s for _, ss in splits for s in ss]
    complete = bool(reps)
    binding_ok = identity_ok = True
    frac, assign, timely = {}, {}, {}
    for seed in seeds:
        row = dict(errors=[])
        report['seeds'][str(seed)] = row
        needed = [(a, seed, m) for a in model_arms for m in ('greedy', 'sampled')] + [('PF', seed, 'PF')]
        missing = [k for k in needed if k not in units]
        if missing:
            complete = False
            row['errors'].append(f'missing units {missing}')
            continue
        offered = set()
        for key in needed:
            u = units[key]
            m = u.get('metrics') or {}
            try:
                _metrics_ok(m)
            except ValueError as exc:
                identity_ok = False
                row['errors'].append(f'{key}: {exc}')
                continue
            offered.add((m['offered_bytes'], m.get('offered_packets')))
            if key[0] == 'PF' and (u.get('source_sha256') != bindings.get('candidate_source') or u.get('weights') != 'PF'
                                   or (device is not None and u.get('device') != device)):
                binding_ok = False
                row['errors'].append(f'{key}: PF source/device binding mismatch')
            if key[0] in expect:
                src, ck, w = expect[key[0]]
                bad = (src is None or w is None or u.get('source_sha256') != src or u.get('weights_sha256') != w
                       or (ck is not None and u.get('checkpoint_sha256') != ck)
                       or (key[0] != 'initial' and ck is None)
                       or (device is not None and u.get('device') != device))
                if bad:
                    binding_ok = False
                    row['errors'].append(f'{key}: source/checkpoint/weights/device binding mismatch')
            if device == 'cuda:0':
                rt = u.get('runtime') or {}
                if not rt.get('cuda') or not rt.get('deterministic'):
                    binding_ok = False
                    row['errors'].append(f'{key}: missing deterministic CUDA runtime')
            frac[key] = 100. * m['timely_bytes'] / m['offered_bytes']
            assign[key] = m['scheduled_user_rbg_assignments']
            timely[key] = m['timely_bytes']
            row[f'{key[0]}-{key[2]}'] = dict(timely_pct=frac[key], assignments=assign[key],
                                             timely_packets=m.get('timely_packets'), offered_packets=m.get('offered_packets'),
                                             stop=u.get('stop'))
        if len(offered) != 1:
            identity_ok = False
            row['errors'].append(f'offered demand differs across arms: {sorted(offered, key=str)}')
    checks = report['checks']
    checks['C1_complete_matrix'] = complete
    checks['C2_bindings'] = binding_ok
    checks['C3_packet_identity'] = identity_ok
    evidence = complete and binding_ok and identity_ok

    def paired(a, b, mode, ss):
        keys = [((a, s, mode), (b, s, mode)) for s in ss]
        if not all(x in frac and y in frac for x, y in keys):
            return None
        return sum(frac[x] - frac[y] for x, y in keys) / len(ss)

    rep_pass = {}
    for r in reps:
        res = dict(checks={}, gains={}, zero_service_seeds=[], negative_seeds={})
        report['replicate_results'][r] = res
        c = f'candidate_{r}'
        service = complete
        for s in seeds:
            k = (c, s, 'greedy')
            if k not in assign or assign[k] < THRESHOLDS['min_trained_greedy_assignments'] or \
                    timely[k] < THRESHOLDS['min_trained_greedy_timely_bytes']:
                service = False
                res['zero_service_seeds'].append(s)
        res['checks']['R1_greedy_service_every_seed'] = service
        ok2 = ok3 = ok4 = bool(splits)
        for name, ss in splits:
            g = dict(learning_greedy_pp=paired(c, 'initial', 'greedy', ss),
                     vs_reference_greedy_pp=paired(c, f'reference_{r}', 'greedy', ss),
                     learning_sampled_pp=paired(c, 'initial', 'sampled', ss),
                     reference_learning_greedy_pp=paired(f'reference_{r}', 'initial', 'greedy', ss),
                     vs_PF_greedy_pp=(sum(frac[(c, s, 'greedy')] - frac[('PF', s, 'PF')] for s in ss) / len(ss)
                                      if all((c, s, 'greedy') in frac and ('PF', s, 'PF') in frac for s in ss) else None))
            res['gains'][name] = g
            res['negative_seeds'][name] = [s for s in ss if (c, s, 'greedy') in frac and ('initial', s, 'greedy') in frac
                                           and frac[(c, s, 'greedy')] - frac[('initial', s, 'greedy')] <= 0]
            ok2 &= g['learning_greedy_pp'] is not None and g['learning_greedy_pp'] > THRESHOLDS['min_learning_gain_pp']
            ok3 &= g['vs_reference_greedy_pp'] is not None and g['vs_reference_greedy_pp'] >= THRESHOLDS['min_gain_vs_reference_pp']
            ok4 &= g['learning_sampled_pp'] is not None and g['learning_sampled_pp'] >= -THRESHOLDS['max_sampled_loss_pp']
        res['checks']['R2_learning_gain_every_split'] = ok2
        res['checks']['R3_no_loss_vs_matched_reference'] = ok3
        res['checks']['R4_sampled_not_degraded'] = ok4
        info = cand.get(r) or {}
        accepted = info.get('accepted_actor_updates')
        change = info.get('actor_parameter_change_l2')
        moved = (type(accepted) is int and accepted >= THRESHOLDS['min_accepted_actor_updates']
                 and isinstance(change, (int, float)) and change > THRESHOLDS['min_actor_parameter_change_l2']
                 and info.get('weights_sha256') not in (None, bindings.get('initial_weights_sha256')))
        res['accepted_actor_updates'] = accepted
        res['actor_parameter_change_l2'] = change
        res['checks']['R5_accepted_actor_updates'] = moved
        rep_pass[r] = all(res['checks'].values())
        res['verdict'] = 'PASS' if rep_pass[r] else 'FAIL'
    checks['C4_every_replicate_passes'] = bool(reps) and all(rep_pass.values())
    resume = bindings.get('resume_check') or {}
    checks['C5_exact_resume_with_accepted_update'] = (resume.get('exact') is True
                                                    and type(resume.get('accepted_after_resume_point')) is int
                                                    and resume['accepted_after_resume_point'] >= 1)
    mu = (bindings.get('baselines') or {}).get('MU-PF')
    checks['C6_baselines_reported'] = complete and isinstance(mu, dict) and 'available' in mu
    agg = {}
    for name, _ in splits:
        agg[name] = {k: interval([report['replicate_results'][r]['gains'][name][k] for r in reps
                                  if report['replicate_results'][r]['gains'][name][k] is not None])
                     for k in ('learning_greedy_pp', 'vs_reference_greedy_pp', 'learning_sampled_pp',
                               'reference_learning_greedy_pp', 'vs_PF_greedy_pp')}
    report['aggregate'] = agg
    report['baselines'] = bindings.get('baselines')
    for name, ok in checks.items():
        if not ok:
            err.append(f'{name} failed')
    report['evidence_complete'] = evidence
    report['passed'] = evidence and all(checks.values())
    report['verdict'] = ('PASS' if report['passed'] else
                         'FAIL: incomplete or mismatched evidence' if not evidence else 'FAIL: scientific criteria')
    report['classification'] = classify(report)
    return report


def classify(report):
    """Plain-language reading of the verdict: proven learning, stabilization only, degradation, or inconclusive."""
    if not report['evidence_complete']:
        return 'inconclusive: incomplete or mismatched evidence'
    if report['passed']:
        return 'proven learning (all replicates, every split)'
    res = report['replicate_results'].values()
    if any(not r['checks']['R1_greedy_service_every_seed'] for r in res):
        return 'failure: trained greedy zero-service collapse in at least one replicate'
    if all(not r['checks']['R5_accepted_actor_updates'] for r in res):
        return 'stabilization only: no replicate accepted an actor update'
    if any(r['checks']['R2_learning_gain_every_split'] for r in res):
        return 'inconsistent: learning gain in some replicates or splits only'
    return 'no learning: accepted updates did not improve greedy timely delivery'


def exit_code(report):
    return EXIT['PASS'] if report['passed'] else (EXIT['INCOMPLETE'] if not report['evidence_complete'] else EXIT['SCIENTIFIC'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--device', choices=('cpu', 'cuda:0'))
    a = ap.parse_args(argv)
    units, errors = load_units(a.root)
    try:
        bindings = json.loads((a.root / 'bindings.json').read_text())
    except (OSError, ValueError) as exc:
        bindings = {}
        errors.append(f'bindings.json: {exc}')
    report = assess(units, bindings, required_device=a.device)
    report['errors'] = errors + report['errors']
    if errors:
        report['passed'] = False
        report['evidence_complete'] = False
        report['verdict'] = 'FAIL: incomplete or mismatched evidence'
        report['classification'] = classify(report)
    report['qualification'] = 'CUDA acceptance' if a.device == 'cuda:0' else 'CPU evidence only (not CUDA evidence)'
    (a.root / 'ACCEPTANCE.json').write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(dict(verdict=report['verdict'], classification=report['classification'], checks=report['checks'],
                          replicates={r: v['verdict'] for r, v in report['replicate_results'].items()}), indent=1))
    return exit_code(report)


if __name__ == '__main__':
    sys.exit(main())
