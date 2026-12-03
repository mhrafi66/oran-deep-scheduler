#!/usr/bin/env python3
"""Interim Campaign21 report: matched evaluation (starting model vs milestone) on the common development seeds, timely /
offered bytes overall and per QoS class (Q0/Q1/Q2 = UE index mod 3; miss budgets 5/10/20%), summed over seeds; training
cost up to the milestone (pure learner vs collection/Sionna); measured RTX segment rates and ETA to 64 cohorts."""
import json, statistics as st, sys, time
from pathlib import Path
import os
R = Path(os.environ.get('ROOT', '/scratch/general/vast/u1472438/oran-campaign21-20261129')); out = []
P = lambda *a: out.append(' '.join(str(x) for x in a))
def ratio(t, o): return f'{t}/{o} = {t / o:.4f}' if o else 'n/a'
def classes(row):
    if 'offered_by_class' in row and isinstance(row['offered_by_class'], list):
        return row['offered_by_class'], row['timely_by_class']
    off = [sum(c['offered_by_class'][k] for c in row['closed_cells']) for k in range(3)]
    fail = [sum(c['failed_by_class'][k] for c in row['closed_cells']) for k in range(3)]
    return off, [o - f for o, f in zip(off, fail)]
def label(l):
    return {'initial_greedy': 'start greedy', 'initial_sampled': 'start sampled', 'trained_greedy': 'trained greedy', 'trained_sampled': 'trained sampled'}.get(l, l)
P(f'# Campaign21 interim report (generated {time.strftime("%Y-%m-%d %H:%M %Z")})\n')
for arm in ('r', 't', 'w', 'xa', 'xc'):
    A = R / arm; P(f'\n## {arm.upper()}\n')
    rows = [json.loads(l) for f in sorted(A.glob('*/stage_timing.jsonl')) for l in open(f) if '"kind": "cohort"' in l] if A.exists() else []
    hw = json.loads((A / 'hardware.json').read_text()) if (A / 'hardware.json').exists() else {}
    if hw: P(f"Hardware {hw['gpu_name']} driver {hw['driver']} CUDA {hw['cuda']} torch {hw['torch']} Sionna {hw['sionna']}; source {hw['source_sha256'][:12]}; config {hw['config_sha256'][:12]}; active cells {hw['active_cells']}\n")
    if arm in ('xa', 'xc'):
        tr = [dict(cohort=r['next_cohort'] - 1, wall=r.get('learner_update_s', 0) + r.get('collection_policy_steps_s', 0) + r.get('collection_world_init_s', 0) + r.get('save_s', 0), learner=r.get('learner_update_s', 0),
                   coll=r.get('collection_policy_steps_s', 0) + r.get('collection_world_init_s', 0), io=r.get('save_s', 0)) for r in rows]
    else:
        tr = [dict(cohort=r['cohort'], wall=r['cohort_wall_s'], learner=r['learner_s'], coll=r.get('teacher_collection_s', 0) + r.get('actor_collection_s', 0),
                   teacher=r.get('teacher_collection_s', 0), io=0) for r in rows]
    done = max([t['cohort'] + 1 for t in tr], default=0)
    P(f'Durable cohorts: {done}/64 ({16 * done}/1024 fresh policy-training TTIs)')
    if tr:
        P(f"Per cohort (median of {len(tr)} measured): wall {st.median(t['wall'] for t in tr):.0f} s; pure learner {st.median(t['learner'] for t in tr):.0f} s; collection/Sionna {st.median(t['coll'] for t in tr):.0f} s"
          + (f"; of which teacher rollouts {st.median(t['teacher'] for t in tr):.0f} s" if arm in ('r', 't', 'w') else ''))
        for M in (8, 16, 64):
            s = [t for t in tr if t['cohort'] < M]
            if len(s) == M: P(f"Training to {16 * M} TTIs: wall {sum(t['wall'] for t in s) / 3600:.2f} h, pure learner {sum(t['learner'] for t in s) / 3600:.2f} h, collection/Sionna {sum(t['coll'] for t in s) / 3600:.2f} h")
        segs = sorted(A.glob('segment-*'))
        P(f"Segments so far: {len(segs)}; remaining cohorts {64 - done}; at the measured median wall per cohort ~{(64 - done) * st.median(t['wall'] for t in tr) / 3600:.1f} GPU-h more (provisional; excludes queue waits and per-job startup)")
    for M in (8, 16, 64):
        E = A / 'eval' / f'tti_{16 * M:04d}'
        F = E / 'summary.json' if (E / 'summary.json').exists() else E / 'evaluation' / 'summary.json'
        if not F.exists(): continue
        S = json.loads(F.read_text()); agg = {}
        for r in S['rows']:
            off, tim = classes(r); g = agg.setdefault(label(r['label']), dict(o=0, t=0, oc=[0, 0, 0], tc=[0, 0, 0], seeds=[], coll=0))
            g['o'] += r['offered_bytes']; g['t'] += r['timely_bytes']; g['seeds'].append(r['seed']); g['coll'] += r.get('collection_s', 0)
            g['oc'] = [a + b for a, b in zip(g['oc'], off)]; g['tc'] = [a + b for a, b in zip(g['tc'], tim)]
        P(f'\n### Matched evaluation at {16 * M} TTIs (checkpoint after {M} cohorts), seeds {sorted(set(sum((g["seeds"] for g in agg.values()), [])))}\n')
        P('| policy | timely/offered bytes | Q0 (5%) | Q1 (10%) | Q2 (20%) |'); P('|---|---|---|---|---|')
        for k, g in agg.items():
            P(f"| {k.replace('trained', f'{16 * M}-TTI')} | {ratio(g['t'], g['o'])} | " + ' | '.join(ratio(t, o) for t, o in zip(g['tc'], g['oc'])) + ' |')
P('\nNotes: timely/offered bytes are summed over seeds and all 21 cells. Collection/Sionna = environment + PHY stepping (RWT: teacher + actor rollouts incl. graph-teacher compute; X: TemporalWorld policy steps incl. actor forward). Pure learner = imitation + teacher-value warm start + actor_update (RWT) or IndependentLearner.update (X).')
txt = '\n'.join(out); print(txt); (R / 'INTERIM_REPORT.md').write_text(txt)
