"""Audit step-1 pass test: first-transmission TBLER over the last 50 TTIs of a link_fidelity_diag run.

OLLA targets 10% BLER; the test passes when the grant-weighted TBLER of the
last 50 TTIs lies in [0.10, 0.15]. Works on final and .partial.json outputs.

Usage: python step1_pass_test.py <run.json> [...]
"""
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    s = d['summary']
    windows = s['by_10tti']
    end = int(windows[-1]['ttis'].split('-')[1]) if windows else 0
    tail = [w for w in windows if int(w['ttis'].split('-')[0]) >= end - 49]
    grants = sum(w['grants'] for w in tail)
    tbler = sum(w['grants'] * w['tbler'] for w in tail) / max(1, grants)
    timely = s.get('timely_fraction_of_resolved')
    if timely is None and 'timely_bytes' in s:
        timely = s['timely_bytes'] / max(1.0, s['timely_bytes'] + s['failed_bytes'])
    verdict = 'PASS' if 0.10 <= tbler <= 0.15 else ('LOW' if tbler < 0.10 else 'HIGH')
    print(f"{path.split('/')[-1]:45s} TTIs 0-{end}  last-50 TBLER {tbler:.3f} ({grants} grants) {verdict}  "
          f"on-time {timely:.3f}" if timely is not None else f"{path} last-50 TBLER {tbler:.3f} {verdict}")
