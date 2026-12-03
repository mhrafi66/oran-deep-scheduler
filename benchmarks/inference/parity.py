#!/usr/bin/env python3
"""Pass 1 parity + summary: compare <NAME>_{fast,graph}.json against <NAME>_reference.json slot by slot.
Decision parity: actor allocation digest (A) and native validated allocation digest (B).
Score parity (bitwise): digest of raw float scores/log-probs + masks + actions in the actor trace."""
import json, sys
from pathlib import Path
R = Path.home() / 'ORAN_Pass1_Inference_20261201/results'
name = sys.argv[1]
ref = json.loads((R / f'{name}_reference.json').read_text())
out = dict(name=name, rows=[])
def summ(d, k):
    x = d[k]['wall_us']['all']['samples']; return x['p50'] / 1e3, x['p95'] / 1e3, x['p99'] / 1e3
for impl in ('reference', 'fast', 'graph', 'graph_host', 'graph_host_fb'):
    f = R / f'{name}_{impl}.json'
    if not f.exists(): continue
    d = json.loads(f.read_text())
    row = dict(impl=impl, gpu=d['gpu'], fast_active=d.get('fast_path_active_at_timing'), runner=d.get('runner'),
               replays=d.get('graph_replays_total'), fallbacks=d.get('fallbacks'), capture_s=d.get('graph_capture_s'),
               capture_MiB=d.get('mem_capture_MiB'), max_MiB=d.get('max_mem_MiB'), failing=d['verification']['n_failing'],
               A=summ(d, 'A_pure_actor'), B=summ(d, 'B_one_cell_scheduler'), mix=d['mix'])
    if impl != 'reference':
        pa = [(r['i'], r['alloc_digest_A'] == s['alloc_digest_A'], r['alloc_digest_B'] == s['alloc_digest_B'],
               r.get('score_digest') == s.get('score_digest')) for r, s in zip(ref['per_slot'], d['per_slot'])]
        # score digests live in rounds/info; fall back to rounds list
        rs = {x['i']: x for x in ref['rounds']}; ds = {x['i']: x for x in d['rounds']}
        score_eq = [rs[i].get('score_digest') == ds[i].get('score_digest') for i in rs]
        row.update(decision_parity_A=sum(x[1] for x in pa), decision_parity_B=sum(x[2] for x in pa),
                   score_parity_bitwise=sum(score_eq), slots=len(pa),
                   first_decision_counterexample=next(({'slot': x[0]} for x in pa if not (x[1] and x[2])), None),
                   first_score_counterexample=next(({'slot': i} for i, e in zip(rs, score_eq) if not e), None))
        # expected replays for graph: (warmup + reps) * 2 calls per slot, one replay per call (R/W/T); X may use 2
        row['calls_timed_plus_warmup'] = len(d['per_slot']) * (d['reps'] + 3) * 2 if True else None
    out['rows'].append(row)
(R / f'{name}_PARITY.json').write_text(json.dumps(out, indent=1))
print(f"| impl | A p50/p95/p99 ms | B p50/p95/p99 ms | decision parity A/B | bitwise score parity | replays (calls) | fallbacks | fast active | capture s / MiB |")
for r in out['rows']:
    par = f"{r.get('decision_parity_A','—')}/{r.get('decision_parity_B','—')} of {r.get('slots','—')}" if r['impl'] != 'reference' else 'reference'
    print(f"| {r['impl']} | {r['A'][0]:.3f} / {r['A'][1]:.3f} / {r['A'][2]:.3f} | {r['B'][0]:.3f} / {r['B'][1]:.3f} / {r['B'][2]:.3f} | {par} | "
          f"{r.get('score_parity_bitwise','—')} | {r['replays']} ({r.get('calls_timed_plus_warmup','—')}) | {r['fallbacks']} | {r['fast_active']} | "
          f"{(r['capture_s'] or 0):.2f} / {(r['capture_MiB'] or 0):.1f} |")
