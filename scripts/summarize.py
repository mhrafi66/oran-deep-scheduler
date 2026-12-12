"""Print a table of the results in a folder of run_sim.py outputs.

Usage::

    python scripts/summarize.py results/xr_load            # one row per run
    python scripts/summarize.py results/xr_load --by-drop  # same, but average over drops

Each row shows the scheduler, the XR load, the drop, cell and UE throughput, and for every
deadline traffic type the share of packets on time and of satisfied UEs. With ``--by-drop``,
runs that differ only in ``run.drop`` are averaged (the count of drops is shown).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

FLOWS = ('dc_5qi82', 'voip', 'xr_cg')


def row(summary):
    s = summary['settings']
    kpi = summary.get('kpi', {})
    out = {
        'cell Mbit/s': kpi.get('cell_throughput_mbps_mean', float('nan')),
        'UE geomean': kpi.get('all', {}).get('geomean', float('nan')),
        'UE 5th pct': kpi.get('all', {}).get('q05', float('nan')),
    }
    for flow in FLOWS:
        d = summary.get('deadline', {}).get(flow)
        if d:
            out[f'{flow} on time %'] = 100 * d['on_time_fraction']
            out[f'{flow} satisfied %'] = 100 * d['satisfied_fraction']
    key = (s['SCHEDULER'] + (f" {Path(s['PLUGIN']).name}" if s['SCHEDULER'] == 'CUSTOM' else ''),
           s['TRAFFIC'], s['XR_UES'], s['CELLS'])
    return key, s['DROP'], out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--by-drop', action='store_true', help='average runs that differ only in the drop')
    args = ap.parse_args()

    runs = []
    for path in sorted(Path(args.folder).glob('*.json')):
        if path.name.endswith(('.core.json', '.partial.json')):
            continue
        summary = json.loads(path.read_text()).get('summary', {})
        if 'settings' in summary:
            runs.append(row(summary))
    if not runs:
        raise SystemExit(f'no run_sim.py outputs in {args.folder}')

    groups = defaultdict(list)
    for key, drop, values in runs:
        groups[key if args.by_drop else key + (drop,)].append(values)
    columns = list(dict.fromkeys(c for _, _, v in runs for c in v))
    head = ['scheduler', 'traffic', 'xr_ues', 'cells', 'drops' if args.by_drop else 'drop'] + columns
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for key in sorted(groups, key=str):
        values = groups[key]
        means = [sum(v.get(c, float('nan')) for v in values) / len(values) for c in columns]
        ident = list(key[:4]) + [len(values) if args.by_drop else key[4]]
        print('| ' + ' | '.join(str(x) for x in ident) + ' | ' + ' | '.join(f'{m:.2f}' for m in means) + ' |')


if __name__ == '__main__':
    main()
