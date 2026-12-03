#!/usr/bin/env python3
"""Aggregate parity / training-compatibility / benchmark results into the top-level deliverables."""
import csv, glob, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

R = H.OUT


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------- parity ----------------
episodes, tot = [], dict(score_calls=0, ttis=0, exact_eager=True, exact_graph=True, fallbacks=0)
ties = dict(slots=0, contested_slots=0, exact_top_ties=0, near_top_ties_rel1e6=0, slots_no_passing_candidate=0)
for f in sorted(glob.glob(str(R / 'parity_both_*.json'))):
    d = json.load(open(f))
    e = dict(file=Path(f).name, arch=d['arch'], cells=d['cells'], users=d['users'], seed=d['seed'],
             protocol_over=d['protocol_over'], ttis=len(d['rows']), score_calls=d['total_score_calls'],
             fallbacks=d['fallbacks'], exact=d['all_exact'], ref_seconds=d['ref_seconds'], mode_seconds=d['mode_seconds'],
             max_abs_score_diff=max(m['max_abs_score_diff'] for r in d['rows'] for m in r['modes'].values()),
             nonzero_assignments=sum(r['nonzero_assignments'] for r in d['rows']),
             retries=sum(r['retries'] for r in d['rows']), available_rbgs=sum(r['available_rbgs'] for r in d['rows']),
             ttis_with_zero_available_rbgs=sum(r['available_rbgs'] == 0 for r in d['rows']),
             tie_stats={k: sum(r.get('tie_stats', {}).get(k, 0) for r in d['rows']) for k in ties})
    for k in ties:
        ties[k] += e['tie_stats'][k]
    episodes.append(e)
    tot['score_calls'] += e['score_calls']; tot['ttis'] += e['ttis']; tot['fallbacks'] += e['fallbacks']
    tot['exact_eager'] &= d['all_exact']['eager']; tot['exact_graph'] &= d['all_exact']['graph']
early = []
for f in ('parity_eager_R_c3_u40_s73100001.json', 'parity_graph_R_c3_u40_s73100001.json'):
    if (R / f).exists():
        d = json.load(open(R / f))
        early.append(dict(file=f, arch=d['arch'], ttis=len(d['rows']), score_calls=d['total_score_calls'],
                          all_exact=d['all_exact'], fallbacks=d['fallbacks']))
tc = {m: json.load(open(R / f'train_compat_{m}.json')) for m in ('graph', 'eager') if (R / f'train_compat_{m}.json').exists()}
bench_par = {}
for f in sorted(glob.glob(str(R / 'benchmark_*_c15.json'))):
    d = json.load(open(f))
    bench_par[d['arch']] = dict(ttis=len(d['rows']), evaluations=sum(r['impl']['reference']['evaluations'] for r in d['rows']),
                                labels_equal={n: all(r['impl'][n]['labels_equal_reference'] for r in d['rows'])
                                              for n in ('eager', 'graph')})
tests = {}
for f in glob.glob(str(R / 'pytest_*.txt')) + glob.glob(str(R / 'existing_suites/pytest_*.txt')):
    tail = [l for l in Path(f).read_text().splitlines() if l.strip()][-1:]
    tests[str(Path(f).relative_to(R))] = tail[0] if tail else ''
parity = dict(
    definition='bitwise: every MU score call (band, candidate set, float32 bits of total and per-UE rates), every SDS result '
               '(allocation tensor, rate/PF-sum bits, evaluation count), teacher labels (values, dtype, device) and stats',
    corpus_totals=tot, tie_statistics=ties, corpus_episodes=episodes, early_runs=early,
    benchmark_15cell_label_parity=bench_par, training_compatibility=tc, tests=tests)
(H.WORK / 'RWT_TEACHER_PARITY_RESULTS.json').write_text(json.dumps(parity, indent=1, default=str))

# ---------------- benchmark CSV ----------------
cols = ['arch', 'impl', 'row', 'tti', 'evaluations', 'n_samples', 'seconds_p50', 'seconds_p95', 'seconds_p99', 'seconds_min',
        'seconds_mean', 'ms_per_evaluation_p50', 'cpu_seconds_mean', 'cpu_to_wall', 'peak_gpu_mem_above_base_MiB',
        'labels_equal_reference', 'speedup_vs_reference_p50', 'kernel_launches', 'graph_launches', 'stream_syncs',
        'aten_item', 'aten_nonzero', 'memcpy', 'first_call_seconds', 'gpu']
out = []
for f in sorted(glob.glob(str(R / 'benchmark_*_c15.json'))):
    d = json.load(open(f))
    for n in ('reference', 'eager', 'graph'):
        allt, allc, evs, mem, eq = [], [], 0, 0, True
        for r in d['rows']:
            v = r['impl'][n]
            out.append(dict(arch=d['arch'], impl=n, row='tti', tti=r['tti'], evaluations=v['evaluations'],
                            n_samples=len(v['seconds']), seconds_p50=pct(v['seconds'], .5), seconds_min=min(v['seconds']),
                            seconds_mean=statistics.mean(v['seconds']),
                            ms_per_evaluation_p50=1e3 * pct(v['seconds'], .5) / max(v['evaluations'], 1),
                            cpu_seconds_mean=statistics.mean(v['cpu_seconds']),
                            cpu_to_wall=sum(v['cpu_seconds']) / sum(v['seconds']),
                            peak_gpu_mem_above_base_MiB=v['peak_gpu_mem_above_base_bytes'] / 2**20,
                            labels_equal_reference=v['labels_equal_reference'], gpu=d['gpu']))
            # steady-state samples: exclude the graph-capturing first call (reported separately)
            secs = v['seconds'][1:] if (n == 'graph' and r['tti'] == d['first_graph_call']['tti']) else v['seconds']
            if v['evaluations'] > 0:             # per-evaluation latency only where MU evaluations happened
                allt += [s / v['evaluations'] for s in secs]
            allc += v['cpu_seconds']; evs += v['evaluations']; mem = max(mem, v['peak_gpu_mem_above_base_bytes'])
            eq &= v['labels_equal_reference']
        ep = sum(pct(r['impl'][n]['seconds'], .5) for r in d['rows'])
        pr = d['torch_profiler'].get(n, {})
        cp = R / f"benchmark_{d['arch']}_c3.json"   # profiler counts from the bounded 3-cell profile run
        if not pr and cp.exists():
            pr = json.load(open(cp))['torch_profiler'].get(n, {})
        per_ev = lambda k: (pr[k] / pr['evaluations']) if pr.get('evaluations') else None
        out.append(dict(arch=d['arch'], impl=n, row='summary_all_ttis', tti='all', evaluations=evs, n_samples=len(allt),
                        seconds_p50=ep, ms_per_evaluation_p50=1e3 * pct(allt, .5), seconds_p95=None, seconds_p99=None,
                        cpu_seconds_mean=statistics.mean(allc), peak_gpu_mem_above_base_MiB=mem / 2**20,
                        labels_equal_reference=eq, kernel_launches=per_ev('kernel_launches'),
                        graph_launches=per_ev('graph_launches'), stream_syncs=per_ev('stream_syncs'),
                        aten_item=per_ev('aten_item'), aten_nonzero=per_ev('aten_nonzero'), memcpy=per_ev('memcpy'),
                        first_call_seconds=d['first_graph_call']['seconds'] if n == 'graph' else None, gpu=d['gpu']))
        s = out[-1]
        s['ms_per_evaluation_p95'] = 1e3 * pct(allt, .95); s['ms_per_evaluation_p99'] = 1e3 * pct(allt, .99)
        s['episode_seconds_sum_of_tti_p50'] = ep
    ref = {o['arch']: o for o in out if o['impl'] == 'reference' and o['row'] == 'summary_all_ttis'}
for o in out:
    r = ref.get(o['arch']) if out else None
    if o['row'] == 'summary_all_ttis' and r:
        o['speedup_vs_reference_p50'] = r['seconds_p50'] / o['seconds_p50']
cols += ['ms_per_evaluation_p95', 'ms_per_evaluation_p99', 'episode_seconds_sum_of_tti_p50']
for o in out:   # per-TTI p95/p99 of the repetitions
    pass
with open(H.WORK / 'RWT_TEACHER_BENCHMARK_RESULTS.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(out)
print(json.dumps(dict(corpus=tot, ties=ties, bench=bench_par,
                      tc={m: {a: v['all_identical'] for a, v in t['archs'].items()} for m, t in tc.items()}), indent=1))
for o in out:
    if o['row'] == 'summary_all_ttis':
        print(o['arch'], o['impl'], f"episode={o['seconds_p50']:.1f}s ms/eval p50={o['ms_per_evaluation_p50']:.3f} "
              f"p95={o['ms_per_evaluation_p95']:.3f} p99={o['ms_per_evaluation_p99']:.3f} speedup={o.get('speedup_vs_reference_p50')}")
