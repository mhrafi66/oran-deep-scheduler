#!/usr/bin/env python3
"""Aggregate W run -> W_TRAINING_BENCHMARK_RESULTS.csv + W_TRAINING_PARITY_RESULTS.json (top level).
usage: aggregate_w.py RUN_DIR"""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RUN = Path(sys.argv[1])
rows = []
for f in sorted(RUN.glob('w_*.json')):
    d = json.load(open(f)); fx = d['fixture']
    acc = [r.get('accepted') for r in d['rows'].get('actor', [])] if isinstance(d['rows'], dict) else None
    rows.append(dict(arm=d['tag'], stage=d['stage'], actor_impl=d['impl']['actor'], vmpo_impl=d['impl']['vmpo'], reject_case=d['reject_case'],
                     scope='MEASURED full stage on captured fixture (pure learner seconds; data already available)',
                     fixture=f"W cohort-12 checkpoint, warm phase, 15 cells x 40 UEs x 18 PRBs, 16 TTIs, 240 snapshots",
                     pure_learner_s=d['pure_learner_seconds'], replay_and_reference_kl_s=d['stages'].get('replay_and_reference_kl'),
                     vmpo_step_s=d['stages'].get('w_adaptive_vmpo_step'), critic_fit_s=d['stages'].get('critic fit_w_values'),
                     peak_gpu_MiB=d['peak_gpu_MiB'], accepted_epochs=None if acc is None else sum(bool(x) for x in acc),
                     attempted_epochs=None if acc is None else len(acc), teacher_collect_s=fx['teacher_collect_seconds'],
                     actor_collect_s=fx['actor_collect_seconds'], gpu=fx['gpu']))
for tag in ('reference', 'fast'):
    tj = RUN / f'cohort_{tag}_W' / 'timing.json'
    if tj.exists():
        d = json.load(open(tj)); r = d['rows'][0]; s = r['stages']; g = lambda k: s.get(k, {}).get('seconds')
        rows.append(dict(arm=f'cohort_{tag}', stage='production warm cohort 0 (Pilot.cohort)', actor_impl='exact_fast' if tag == 'fast' else 'reference',
                         vmpo_impl='cached' if tag == 'fast' else 'reference', reject_case=False,
                         scope='MEASURED full production cohort (includes collection; learner stages broken out)',
                         fixture='fresh W cohort 0 from the fullscale config (seed 27111903 family), 4 teacher episodes',
                         pure_learner_s=(g('imitate') or 0) + (g('actor_update') or 0) + (g('teacher_values(warmstart)') or 0),
                         replay_and_reference_kl_s=None, vmpo_step_s=None, critic_fit_s=None, peak_gpu_MiB=r['peak_gpu_bytes'] / 2**20,
                         accepted_epochs=None, attempted_epochs=None, teacher_collect_s=g('collect[teacher]'), actor_collect_s=g('collect[actor]'),
                         gpu=d['gpu'], cohort_wall_s=r['wall_seconds'], imitate_s=g('imitate'), actor_update_s=g('actor_update'),
                         warmstart_s=g('teacher_values(warmstart)'), teacher_labels_s=g('teacher_actions[teacher]')))
keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(ROOT / 'W_TRAINING_BENCHMARK_RESULTS.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
par = dict(run=str(RUN), comparisons={f.stem: json.load(open(f)) for f in sorted(RUN.glob('compare_*.json'))})
cc = RUN / 'cohort_compare.json'
if cc.exists():
    par['cohort_compare'] = json.load(open(cc))
(ROOT / 'W_TRAINING_PARITY_RESULTS.json').write_text(json.dumps(par, indent=1, default=str))
for r in rows:
    print(r['arm'], round(r['pure_learner_s'], 1), r.get('cohort_wall_s'))
