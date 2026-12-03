#!/usr/bin/env python3
"""Aggregate e2e results -> RT_TRAINING_PARITY_RESULTS.json, RT_TRAINING_BENCHMARK_RESULTS.csv (top level)."""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'e2e_opt/results'


def load(p):
    p = R / p
    return json.load(open(p)) if p.exists() else None


base = load('baseline_R/timing.json'); opt = load('optimized_R/timing.json')
par = dict(note='bitwise = torch.equal on every tensor; near-exact metrics are relative L2 / max-abs vs the reference run',
           critic={}, phy={}, integrated={}, tests={})
for arch in 'RT':
    for kind in ('freeze', 'fit'):
        d = load(f'critic_replay_{arch}_actor_{kind}.json')
        if not d:
            continue
        for entry in d[kind]:
            par['critic'][f'{arch}_{kind}'] = {k: {kk: vv for kk, vv in v.items() if kk not in ('reports',)} for k, v in entry['impls'].items()}
            par['critic'][f'{arch}_{kind}']['_reports'] = {k: v.get('reports') for k, v in entry['impls'].items() if 'reports' in v}
a, b = load('phy_profile_R_cap12.json'), load('phy_profile_R_cap2400.json')
if a and b:
    par['phy'] = dict(per_tti_digest_equal=[x == y for x, y in zip(a['digests'], b['digests'])],
                      digest_covers='csi_snapshot, effective_channels, public rates, report validity, decisions, transport records',
                      rng_digest_cap12=a['rng_digest'], rng_digest_cap2400=b['rng_digest'],
                      rng_digest_note='profiler digest hashed repr() of nested RNG state (weak); RNG neutrality is established by '
                                      'the direct CPU test (generation, regeneration, cache hit leave every RNG field equal) and by '
                                      'the closed-loop checkpoint RNG comparison below',
                      regenerations_cap12=a['regeneration_reuse_distance'], regenerations_cap2400=b['regeneration_reuse_distance'],
                      cir_entry_bytes=a['cir_entry_bytes'][0], wall_6tti=[sum(r['wall'] for r in a['rows']), sum(r['wall'] for r in b['rows'])])
cmp = load('integrated_compare.json')
if cmp:
    par['integrated'] = cmp
for f in ('pytest_critic_fast.txt', 'pytest_existing_working.txt', 'pytest_all_working.txt', 'pytest_all_scratch_patched_frozen.txt'):
    p = R / f
    if p.exists():
        lines = [l for l in p.read_text().splitlines() if l.strip()]
        par['tests'][f] = lines[-1] if lines else ''
(ROOT / 'RT_TRAINING_PARITY_RESULTS.json').write_text(json.dumps(par, indent=1, default=str))

rows = []
for name, d in (('baseline_graph_teacher', base), ('optimized_shared_critic_cir_cache', opt)):
    if not d:
        continue
    r = d['rows'][0]
    for k, v in sorted(r['stages'].items()):
        rows.append(dict(arm=name, arch='R', scope='warm cohort 0 (production Pilot.cohort)', item=k, seconds=v['seconds'], calls=v['calls']))
    rows.append(dict(arm=name, arch='R', scope='warm cohort 0', item='COHORT_WALL', seconds=r['wall_seconds'], calls=1))
    rows.append(dict(arm=name, arch='R', scope='warm cohort 0', item='peak_gpu_MiB', seconds=r['peak_gpu_bytes'] / 2**20, calls=''))
    rows.append(dict(arm=name, arch='R', scope='warm cohort 0', item='peak_rss_GB', seconds=d['peak_rss_kb'] / 2**20, calls=''))
for arch in 'RT':
    for kind in ('freeze', 'fit'):
        d = load(f'critic_replay_{arch}_actor_{kind}.json')
        if not d:
            continue
        for k, v in d[kind][0]['impls'].items():
            rows.append(dict(arm=k, arch=arch, scope=f'critic replay ({kind}_prefix, actor phase, real capture)', item='seconds',
                             seconds=min(v['seconds']), calls=len(v['seconds'])))
            rows.append(dict(arm=k, arch=arch, scope=f'critic replay ({kind})', item='peak_gpu_MiB', seconds=v['peak_gpu_MiB'], calls=''))
for d, cap in ((a, 12), (b, 2400)):
    if d:
        for r in d['rows']:
            for k, v in r['stages'].items():
                rows.append(dict(arm=f'cir_cache_{cap}', arch='R', scope=f'PHY world.policy_step TTI {r["tti"]}', item=k, seconds=v, calls=r['counts'].get(k, '')))
            rows.append(dict(arm=f'cir_cache_{cap}', arch='R', scope=f'PHY world.policy_step TTI {r["tti"]}', item='TTI_WALL', seconds=r['wall'], calls=''))
with open(ROOT / 'RT_TRAINING_BENCHMARK_RESULTS.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['arm', 'arch', 'scope', 'item', 'seconds', 'calls']); w.writeheader(); w.writerows(rows)
print('parity keys', list(par['critic']), 'rows', len(rows))
