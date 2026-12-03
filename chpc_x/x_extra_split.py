#!/usr/bin/env python3
"""Additional fail-closed replication split for the GPU acceptance (non-fingerprinted; can only make PASS harder).

The CPU ablation (x_repair2/REPORT.md) selected the credit-only learner C after its results on the predeclared pilot,
fresh and confirmation seeds were known. A confirmatory run must therefore also pass on seeds no run has ever used. These
seeds were declared on 2026-11-23 before any evaluation on them (x_repair2/TRACKER.md):

    25790023 25791032 25792041 25793050

For every declared replicate b of the candidate this requires, on EVERY extra seed: greedy service (>= 1 assignment and
>= 1 timely byte) and identical offered demand across initial, candidate, reference and PF. Over the split it also
requires a paired mean (candidate - initial) greedy timely-byte percentage > 0 and a sampled loss of at most 2 pp.
Writes <out>; exit 0 pass, 3 scientific fail, 2 missing or mismatched units.

    x_extra_split.py --eval RUN/eval --replicates b0 b1 b2 --seeds 25790023 ... --out RUN/acceptance/EXTRA_SPLIT.json
"""
import argparse, json, sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', type=Path, required=True); ap.add_argument('--replicates', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--candidate-prefix', default='candidate_'); ap.add_argument('--reference-prefix', default='reference_')
    a = ap.parse_args(argv)
    errors, res = [], dict(schema='x-extra-split-v1', seeds=a.seeds, replicates={})
    def unit(arm, s, m):
        p = a.eval / arm / f'{s}-{m}.json'
        try:
            u = json.loads(p.read_text()); mt = u['metrics']
            if mt['timely_bytes'] + mt['failed_bytes'] != mt['offered_bytes'] or mt['offered_bytes'] <= 0 or mt['physical_ttis'] != 16:
                raise ValueError('ledger')
            return u
        except Exception as exc:
            errors.append(f'{p}: {type(exc).__name__}: {exc}')
            return None
    pct = lambda u: 100. * u['metrics']['timely_bytes'] / u['metrics']['offered_bytes']
    ok_all = True
    for b in a.replicates:
        r = dict(service=True, greedy_gain_pp=None, sampled_gain_pp=None, per_seed={})
        g, sm = [], []
        for s in a.seeds:
            us = {k: unit(*k) for k in [('initial', s, 'greedy'), ('initial', s, 'sampled'), (a.candidate_prefix + b, s, 'greedy'),
                                        (a.candidate_prefix + b, s, 'sampled'), (a.reference_prefix + b, s, 'greedy'), ('PF', s, 'PF')]}
            if any(v is None for v in us.values()):
                continue
            if len({v['metrics']['offered_bytes'] for v in us.values()}) != 1:
                errors.append(f'offered demand differs on seed {s}'); continue
            cg = us[(a.candidate_prefix + b, s, 'greedy')]['metrics']
            if cg['scheduled_user_rbg_assignments'] < 1 or cg['timely_bytes'] < 1:
                r['service'] = False
            g.append(pct(us[(a.candidate_prefix + b, s, 'greedy')]) - pct(us[('initial', s, 'greedy')]))
            sm.append(pct(us[(a.candidate_prefix + b, s, 'sampled')]) - pct(us[('initial', s, 'sampled')]))
            r['per_seed'][str(s)] = dict(greedy_gain_pp=g[-1], sampled_gain_pp=sm[-1], assignments=cg['scheduled_user_rbg_assignments'])
        if len(g) == len(a.seeds):
            r['greedy_gain_pp'] = sum(g) / len(g); r['sampled_gain_pp'] = sum(sm) / len(sm)
            r['passed'] = r['service'] and r['greedy_gain_pp'] > 0 and r['sampled_gain_pp'] >= -2.0
        else:
            r['passed'] = False
        ok_all &= r['passed']
        res['replicates'][b] = r
    res['errors'] = errors
    res['complete'] = not errors
    res['verdict'] = 'FAIL: incomplete or mismatched evidence' if errors else ('PASS' if ok_all else 'FAIL: scientific criteria')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(verdict=res['verdict'], replicates={b: (v.get('greedy_gain_pp'), v.get('passed')) for b, v in res['replicates'].items()})))
    return 2 if errors else (0 if ok_all else 3)


if __name__ == '__main__':
    sys.exit(main())
