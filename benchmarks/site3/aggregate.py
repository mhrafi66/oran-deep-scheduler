#!/usr/bin/env python3
"""Aggregate a Stage 3f run directory into SITE3_TIMING.csv (one row per measurement)."""
import csv, json, sys
from pathlib import Path
RUN = Path(sys.argv[1]); OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN / 'SITE3_TIMING.csv'
rows = []
for f in sorted(RUN.glob('A_*.json')):
    d = json.load(open(f)); s = d['summary']
    rows.append(dict(mode='A_sched_alone', run=f.stem, arch=d.get('arch', 'PF' if d.get('policy') == 'pf' else 'X-C'),
                     variant=d.get('policy', 'greedy' if d.get('greedy') else 'sampled') + ('+perturb_remote' if d.get('perturb_remote') else '') + ('+shared_report' if d.get('share_report') else ''),
                     site_ms_p50=s['site_ms_p50'], site_ms_p95=s['site_ms_p95'], site_ms_p99=s['site_ms_p99'], site_ms_max=s['site_ms_max'],
                     per_cell_ms_p50=s['per_cell_ms_p50'], miss_rate_0p5ms=1.0, peak_gpu_MiB=s['peak_gpu_MiB'],
                     decisions_match=s.get('decisions_match'), note=('pf_incompatible=%d' % len(d.get('pf_incompatible', [])) if d.get('policy') == 'pf' else d.get('label', ''))))
for f in sorted(RUN.glob('B_*.json')):
    d = json.load(open(f))
    for r in d['rows']:
        rows.append(dict(mode='B_learn_alone', run=f.stem, arch='X-C', variant=('perturb_remote' if d['perturb_remote'] else 'clean') + f"_cohort{r['cohort']}",
                         update_s=r['update_seconds'], ppo_s=r['stages'].get('ppo_epochs'), diag_s=r['stages'].get('surrogate_gradient_diagnostic'),
                         publish_s=r['publish_seconds'], site_ttis=r['site_ttis'], site_ttis_per_s=r['site_ttis'] / r['update_seconds'],
                         data_fraction=(r['site_ttis'] / r['update_seconds']) / 2000.0, peak_gpu_MiB=r['peak_gpu_MiB'], optimizer_steps=r['optimizer_steps'],
                         accepted=r['accepted'], note='actor_sha256=' + r['actor_sha256'][:16]))
c = RUN / 'C_xc_concurrent/concurrent.json'
if c.exists():
    s = json.load(open(c))['summary']
    rows.append(dict(mode='C_concurrent', run='C_xc_concurrent', arch='X-C', variant=f"{s['arrivals']}arrivals@{s['slot_ms']}ms",
                     site_ms_p50=s['latency_ms']['p50'], site_ms_p95=s['latency_ms']['p95'], site_ms_p99=s['latency_ms']['p99'], site_ms_max=s['latency_ms']['max'],
                     miss_rate_0p5ms=s['deadline_misses_site_slot'] / s['arrivals'], miss_rate_100us=s['deadline_misses_100us_site'] / s['arrivals'],
                     longest_miss_run=s['longest_miss_run_site_slot'], service_ms_p50=s['service_ms_per_slot_p50'], final_queue_slots=s['final_queue_slots'],
                     update_s=';'.join('%.2f' % r['update_seconds'] for r in s['learner_rows'] if r.get('accepted')),
                     note=f"updates_during_scheduling={s['learner_updates_completed_while_scheduling']}; weight_loads={len(s['weight_loads'])}"))
keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(OUT, len(rows), 'rows')
