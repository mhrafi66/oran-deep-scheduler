#!/usr/bin/env python3
"""Aggregate site_bench/runs/rev2/*.json into SITE3_REV2_TIMING.csv (one row per measurement, boundary-labelled)."""
import csv, json, sys
from pathlib import Path
R = Path(sys.argv[1]); OUT = Path(sys.argv[2])
rows = []
for f in sorted(R.glob('actor_*.json')):
    d = json.load(open(f))
    for grp, src in (('per_cell', d['per_cell']), ('sequential_3_cells', d['sequential_three_cells'])):
        for cls, v in src.items():
            if not v['unique']:
                continue
            w = v['wall_us']; e = v['event_us']
            rows.append(dict(boundary='1_actor_only', label='site-local', arch=d['arch'], variant=f"{d['impl']}/{d['mode']}", scope=grp, slot_class=cls,
                             unique=v['unique'], samples=w['n'], p50_ms=w['p50'] / 1e3, p95_ms=w['p95'] / 1e3, p99_ms=w['p99'] / 1e3, max_ms=w['max'] / 1e3,
                             event_p50_ms=e['p50'] / 1e3, note=f"replays={d['graph_replays_timed']} calls={d['calls_timed']} fallbacks={d['fallbacks_during_run']}"))
for f in sorted(R.glob('e2e_*.json')):
    d = json.load(open(f)); s = d['summary']
    rows.append(dict(boundary='2_full_scheduler' + ('_attribution' if d['attribute'] else ''), label='site-local', arch=d['arch'],
                     variant=f"{d['actor']}/{d['mode']}" + ('/shared_report' if d['share_report'] else ''), scope='site_slot_3_cells', slot_class='all',
                     unique=d['unique_slots'], samples=s['slot_ms']['n'], p50_ms=s['slot_ms']['p50'], p95_ms=s['slot_ms']['p95'], p99_ms=s['slot_ms']['p99'],
                     max_ms=s['slot_ms']['max'], note=json.dumps({k: round(v, 2) for k, v in s['stage_ms_mean'].items()}) if d['attribute'] else
                     f"decisions_match_recorded={s['decisions_match_recorded']}/96"))
for f in sorted(R.glob('sionna_*.json')):
    d = json.load(open(f)); s = d['simulation_s_per_tti']
    rows.append(dict(boundary='3_simulation', label='simulation cost', arch='X-C world', variant=f"{d['mode']}/{d['prbs']}PRB", scope='world_TTI_21_cells',
                     slot_class='all', unique=d['ttis'], samples=d['ttis'], p50_ms=(s['p50'] or 0) * 1e3, max_ms=(s['max'] or 0) * 1e3, mean_ms=(s['mean'] or 0) * 1e3,
                     note=json.dumps({k: round(v, 3) for k, v in d['component_mean_s'].items()}) + f" replay={d['replay_feedback_bitwise']} incompat={d['incompatibility']}"))
for f in sorted(R.glob('learn_*.json')):
    d = json.load(open(f))
    rows.append(dict(boundary='4_local_learner', label='site-local', arch='X-C', variant=f"{d['config']}{d['block'] * 16}", scope='one update',
                     slot_class='fresh unique slots', unique=d['unique_site_slots_in_update'], samples=1, mean_ms=d['total_update_s'] * 1e3,
                     note=f"mandatory={d['mandatory_s']:.2f}s diag={d['diagnostic_s']:.2f}s publish={d['publish_s']:.4f}s slots/s={d['unique_site_slots_per_s']:.3f} "
                          f"stream={d['fraction_of_2000_slot_per_s_stream']:.5f} epochs={d['epochs_run']} accepted={d['accepted']} gpuMiB={d['peak_gpu_MiB']:.0f}"))
for f in sorted(R.glob('C2_*/concurrent2.json')):
    s = json.load(open(f))['summary']
    rows.append(dict(boundary='5_contention', label='site-local', arch='X-C', variant=f.parent.name, scope='served site slots', slot_class='all',
                     unique=32, samples=s['served'], p50_ms=s['latency_ms']['p50'], p95_ms=s['latency_ms']['p95'], p99_ms=s['latency_ms']['p99'], max_ms=s['latency_ms']['max'],
                     note=f"arrived={s['arrived']} served={s['served']} dropped={s['dropped_stale']} outstanding={s['outstanding_at_end']} miss0.5={s['miss_rate_0p5ms']:.6f} "
                          f"actor_p50={s['actor_ms_per_slot']['p50']:.2f} service_p50={s['service_ms']['p50']:.1f} updates={s['learner_updates_completed_in_window']} "
                          f"learner={[round(l['update_call_s'], 2) for l in s['learner']]}"))
keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(OUT, len(rows))
