#!/usr/bin/env python3
"""Tabulate matched X evaluation units across arms and training replicates (CPU or CUDA run directory).

Layout: RUN/eval/<model>/<seed>-<mode>.json (x_eval_unit outputs) and RUN/train/<model>/results.json. <model> is e.g.
initial, PF, rep_b0, ref_b1. Writes RUN/replicates.json and prints per-seed timely packets / assignments, split means,
and each model's actor-update history (accepted PPO epochs; gate decisions with p-values)."""
import json, sys
from pathlib import Path

PILOT = (22490017, 22491026, 22492035, 22493044); FRESH = (23590019, 23591028); CONF = (24690017, 24691026)


def main(run):
    run = Path(run); ev = run / 'eval'; out = dict(models={}, splits=dict(pilot=PILOT, fresh=FRESH, confirmation=CONF))
    for d in sorted(p for p in ev.iterdir() if p.is_dir()):
        units = {}
        for f in d.glob('*.json'):
            u = json.loads(f.read_text()); m = u['metrics']
            units[f"{u['seed']}-{u['mode']}"] = dict(timely_packets=m['timely_packets'], offered_packets=m['offered_packets'],
                timely_pct=100. * m['timely_bytes'] / m['offered_bytes'], assignments=m['scheduled_user_rbg_assignments'],
                stop=u.get('stop'), ack=u.get('phy', {}).get('ack'), nack=u.get('phy', {}).get('nack'),
                checkpoint=u.get('checkpoint_sha256'), source=u.get('source_sha256'))
        entry = dict(units=units, split_mean_pct={})
        for name, seeds in (('pilot', PILOT), ('fresh', FRESH), ('confirmation', CONF)):
            for mode in ('greedy', 'sampled', 'PF'):
                vals = [units[f'{s}-{mode}']['timely_pct'] for s in seeds if f'{s}-{mode}' in units]
                if len(vals) == len(seeds):
                    entry['split_mean_pct'][f'{name}-{mode}'] = sum(vals) / len(vals)
        res = run / 'train' / d.name / 'results.json'
        if res.exists():
            reps = json.loads(res.read_text())['reports']
            entry['updates'] = [dict(cohort=r['cohort'], timely=r['timely_bytes'],
                                     accepted_epochs=sum(bool(x.get('accepted')) for x in (r['update'].get('actor') or [])),
                                     gate=(r['update'].get('x_gate') or {}).get('decision'),
                                     p=(r['update'].get('x_gate') or {}).get('p_value')) for r in reps]
        out['models'][d.name] = entry
    (run / 'replicates.json').write_text(json.dumps(out, indent=1, default=str))
    for name, e in out['models'].items():
        print(f'{name:12s}', ' '.join(f'{k}={v:.2f}' for k, v in sorted(e['split_mean_pct'].items())))
        g = [f"{s}:{e['units'].get(f'{s}-greedy', {}).get('timely_packets')}/{e['units'].get(f'{s}-greedy', {}).get('assignments')}"
             for s in PILOT + FRESH + CONF if f'{s}-greedy' in e['units']]
        if g:
            print('   greedy timely/assign', ' '.join(g))
        if e.get('updates'):
            print('   updates', [(u['cohort'], u['accepted_epochs'], u['gate'], None if u['p'] is None else round(u['p'], 3)) for u in e['updates']])


if __name__ == '__main__':
    main(sys.argv[1])
