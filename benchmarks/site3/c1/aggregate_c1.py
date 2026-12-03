#!/usr/bin/env python3
"""Aggregate Stage C1 (one cell, one TTI) timing JSONs into a markdown table + CSV."""
import csv, json, statistics, sys
from pathlib import Path
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'ORAN_Site3_Deployment_Benchmark/site_bench/runs/c1'
ORDER = ['XC_0000', 'XC_0256', 'XC_1024', 'XA_1024', 'XA_0656', 'R_0304', 'R_0096', 'T_0224', 'T_0080', 'W_0512', 'W_0208', 'S_pilot']
rows = []
for name in ORDER:
    f = D / f'{name}.json'
    if not f.exists(): continue
    d = json.loads(f.read_text())
    def s(k, n, field='wall_us'):
        x = d[k][field][n]['samples']; return x
    r = dict(run=name, label=d['label'], arch=d['arch'], gpu=d['gpu'], host=d['host'], checkpoint=d['checkpoint'],
             weights=d['weights_sha256'][:12], busy=d['mix']['busy'], empty=d['mix']['empty'], slots=d['unique_slots'], reps=d['reps'],
             failing=d['verification']['n_failing'], suspect=d['verification']['n_suspect'],
             report_reads=sum(v['report_reads'] for v in d['verification']['per_row']),
             freezes=sum(v['counts'].get('freeze_transmitter_from_report', 0) for v in d['verification']['per_row']),
             actor_calls=sorted({v['counts'].get('actor_forward') for v in d['verification']['per_row']}))
    for k, tag in (('A_pure_actor', 'A'), ('B_one_cell_scheduler', 'B')):
        for n in ('all', 'busy', 'empty'):
            x = s(k, n)
            if x['n']:
                r[f'{tag}_{n}'] = f"{x['p50']/1e3:.2f} / {x['p95']/1e3:.2f} / {x['p99']/1e3:.2f}"
                r[f'{tag}_{n}_miss'] = f"{x['miss_0p5ms']}/{x['n']}"
            else:
                r[f'{tag}_{n}'] = '—'; r[f'{tag}_{n}_miss'] = '—'
        ev = s(k, 'all', 'event_us'); r[f'{tag}_event_p50'] = f"{ev['p50']/1e3:.2f}"
    busy = [x for x in d['rounds'] if x['cls'] == 'busy']
    if d['arch'] == 'X':
        r['rounds'] = (f"goal {statistics.mean(x['goal_rounds'] for x in busy):.2f}, bundle {statistics.mean(x['bundle_rounds'] for x in busy):.2f}, "
                       f"residual adds {statistics.mean(x['residual_adds'] for x in busy):.1f} (busy mean); goal STOP-only busy slots "
                       f"{sum(x['goal_rounds'] == 0 for x in busy)}") if busy else '—'
    elif d['arch'] in ('R', 'T'):
        r['rounds'] = f"genuine stages {statistics.mean(x['stage_genuine'] for x in busy):.1f}, adds {statistics.mean(x['stage_adds'] for x in busy):.1f} (busy mean)" if busy else '—'
    else:
        r['rounds'] = f"group actions {statistics.mean(x['group_actions'] for x in busy):.1f} (busy mean)" if busy else '—'
    rows.append(r)
with open(D / 'C1_TIMING.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + [k for r in rows for k in r if k not in rows[0]]); w.writeheader(); [w.writerow(r) for r in rows]
print('| Run | GPU | busy/empty slots | A pure actor all p50/p95/p99 ms | A busy | A empty | B scheduler all p50/p95/p99 ms | B busy | B empty | 0.5 ms misses (A all, B all) | decision rounds | verification |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    print(f"| {r['label']} | {r['gpu'].replace('NVIDIA ','')} | {r['busy']}/{r['empty']} | {r['A_all']} | {r['A_busy']} | {r['A_empty']} | {r['B_all']} | {r['B_busy']} | {r['B_empty']} | "
          f"{r['A_all_miss']}, {r['B_all_miss']} | {r['rounds']} | actor calls {r['actor_calls']}, failing {r['failing']}, multi-cell axes {r['suspect']}, report reads {r['report_reads']}, freezes {r['freezes']} |")
