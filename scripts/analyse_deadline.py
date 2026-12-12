"""deadline_v1 evaluation summary (docs/EVALUATION_SPEC_DEADLINE_TRAFFIC.md, frozen at 55e7205).

Usage: python analyse_D.py <dir with D_x<N>_<scheduler>_drop<d>.json>

Prints, per load point N_XR:

- per scheduler: mean over the 4 evaluation drops of the primary metrics (XR satisfied, 5QI 82 on time and
  satisfied), the guard metric (best-effort geomean and q05) and the secondary ones;
- the XR capacity of each scheduler: the largest N_XR with at least 90% of XR UEs satisfied, pooled over
  drops;
- the section-6 win rule for every scheduler pair.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ('PF', 'MU_BASELINE', 'MU_PF_GREEDY', 'MU_MLWDF', 'D1', 'S2')
NAMES = {'PF': 'PF (single-user)', 'MU_BASELINE': 'MU Baseline', 'MU_PF_GREEDY': 'MU PF Greedy',
         'MU_MLWDF': 'MU M-LWDF', 'D1': '1LDS-DSACD', 'S2': '2LDS-SACD'}
PRIMARY = ('xr_sat', 'dc_on')


def load(d):
    runs = defaultdict(dict)       # (load, drop) -> scheduler -> metrics
    for path in Path(d).glob('D_x*_drop*.json'):
        m = re.match(r'D_x(\d+)_(.+)_drop(\d+)\.json$', path.name)
        if not m:
            continue
        s = json.load(open(path))['summary']
        dl, k = s.get('deadline', {}), s['kpi']
        get = lambda kind, key: dl.get(kind, {}).get(key, float('nan'))
        runs[(int(m.group(1)), int(m.group(3)))][m.group(2)] = dict(
            xr_sat=get('xr_cg', 'satisfied_fraction'), xr_on=get('xr_cg', 'on_time_fraction'),
            xr_ues=get('xr_cg', 'ues'),
            dc_on=get('dc_5qi82', 'on_time_fraction'), dc_sat=get('dc_5qi82', 'satisfied_fraction'),
            voip_sat=get('voip', 'satisfied_fraction'),
            unresolved=sum(v.get('unresolved', 0) for v in dl.values()),
            be_geo=k['best_effort']['geomean'], be_q05=k['best_effort']['q05'],
            cell=k['cell_throughput_mbps_mean'], bler=s['tbler_mean'])
    return runs


def pct(x):
    return f'{100 * x:.1f}%'


def main():
    runs = load(sys.argv[1] if len(sys.argv) > 1 else '.')
    loads = sorted({n for n, _ in runs})
    scheds = [s for s in ORDER if any(s in v for v in runs.values())]
    capacity = {}
    for n in loads:
        drops = sorted(d for m, d in runs if m == n)
        print(f'\n## N_XR = {n} ({len(drops)} drops)\n')
        print('| Scheduler | XR satisfied | XR frames on time | 5QI 82 on time | 5QI 82 satisfied | Voice satisfied '
              '| BE geomean Mbps | BE q05 Mbps | Cell Mbps | BLER | Unresolved |')
        print('|---|---|---|---|---|---|---|---|---|---|---|')
        for s in scheds:
            rows = [runs[(n, d)][s] for d in drops if s in runs[(n, d)]]
            if not rows:
                continue
            mean = lambda key: float(np.nanmean([r[key] for r in rows]))
            # Pooled XR satisfied fraction (UE-weighted), for the capacity.
            ues = sum(r['xr_ues'] for r in rows)
            pooled = sum(r['xr_sat'] * r['xr_ues'] for r in rows) / max(1, ues)
            capacity.setdefault(s, {})[n] = pooled
            print(f'| {NAMES[s]} ({len(rows)}) | {pct(pooled)} | {pct(mean("xr_on"))} | {pct(mean("dc_on"))} | '
                  f'{pct(mean("dc_sat"))} | {pct(mean("voip_sat"))} | {mean("be_geo"):.3f} | {mean("be_q05"):.3f} | '
                  f'{mean("cell"):.1f} | {mean("bler"):.3f} | {sum(r["unresolved"] for r in rows)} |')
    print('\n## XR capacity (largest N_XR with at least 90% of XR UEs satisfied, pooled over drops)\n')
    print('| Scheduler | ' + ' | '.join(f'N={n}' for n in loads) + ' | Capacity |')
    print('|---|' + '---|' * (len(loads) + 1))
    for s in scheds:
        ok = [n for n in loads if capacity.get(s, {}).get(n, 0) >= .9]
        cap = max(ok) if ok else f'< {loads[0]}'
        print(f'| {NAMES[s]} | ' + ' | '.join(pct(capacity.get(s, {}).get(n, float('nan'))) for n in loads) + f' | {cap} |')

    print('\n## Section-6 win rule: row beats column? (primary better by > 2 s.e., all drops agree, '
          'best-effort geomean no more than 5% below)\n')
    for n in loads:
        drops = sorted(d for m, d in runs if m == n)
        print(f'\nN_XR = {n}:\n')
        print('| | ' + ' | '.join(NAMES[s] for s in scheds) + ' |')
        print('|---|' + '---|' * len(scheds))
        for a in scheds:
            cells = []
            for b in scheds:
                if a == b:
                    cells.append('')
                    continue
                pair = [(runs[(n, d)][a], runs[(n, d)][b]) for d in drops if a in runs[(n, d)] and b in runs[(n, d)]]
                if len(pair) < 2:
                    cells.append('n/a')
                    continue
                be = np.mean([x['be_geo'] / y['be_geo'] - 1 for x, y in pair])
                won = []
                for key in PRIMARY:
                    diff = np.array([x[key] - y[key] for x, y in pair])
                    se = diff.std(ddof=1) / np.sqrt(len(diff))
                    if diff.mean() > 2 * se and (diff > 0).all() and be >= -.05:
                        won.append(f'{key} +{100 * diff.mean():.1f} pts')
                cells.append('; '.join(won) if won else '-')
            print(f'| {NAMES[a]} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
