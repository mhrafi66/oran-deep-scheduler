#!/usr/bin/env python3
"""Exact parity: reference teacher_actions vs teacher_actions_fast on identical, physically evolving world states.

Per (arch, config, seed) episode: at every TTI both teachers run on the SAME world state (the teacher is a pure
function of the public state; the PF history update in policy_inputs is idempotent within a TTI). Compared bitwise:
labels (values, dtype, device), stats (evaluation counts), every MU score call in order (band, candidate tuple, total
rate bits, per-UE rate bits) and every SDS result (allocation, per-RBG rate bits, PF-sum bits, evaluation count). The
world is then stepped teacher-forced with the REFERENCE labels and the architecture's real actor (as collect does).
Also records max abs numeric difference (0 when bitwise) and fallback usage.
"""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='R'); ap.add_argument('--cells', type=int, default=3); ap.add_argument('--ttis', type=int, default=16)
ap.add_argument('--seed', type=int, default=73100001); ap.add_argument('--users', type=int, default=40)
ap.add_argument('--over', default='{}', help='JSON protocol overrides'); ap.add_argument('--tag', default='')
ap.add_argument('--out', default=None); ap.add_argument('--mode', default='both', choices=['eager', 'graph', 'both'])
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.rwt import teacher as TM, teacher_fast as TF
over = json.loads(a.over)
p = H.protocol(active_cells=a.cells, users=a.users, **over)
world = H.make_world(p, a.seed)
actor = H.load_actor(a.arch)
fallbacks = {'n': 0}
orig_ref = TF._ref.teacher_actions
rows = []
for t in range(min(a.ttis, p.total)):
    with torch.no_grad(), H.Tracer(TM) as tr_ref:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        lab_r, st_r = TM.teacher_actions(world, a.arch, mu=True)
        torch.cuda.synchronize(); t_ref = time.perf_counter() - t0
    res = {}
    TF.DEBUG_SLOTS = [] if a.mode in ('both', 'eager') else None
    for mode, fn in (('eager', TF.teacher_actions_fast), ('graph', TF.teacher_actions_graph)):
        if a.mode not in ('both', mode):
            continue
        fb0 = fallbacks['n']
        def counting(*x, **k):
            fallbacks['n'] += 1
            return orig_ref(*x, **k)
        TF._ref.teacher_actions = counting
        try:
            with torch.no_grad(), H.Tracer(TF) as tr_fast:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                lab_f, st_f = fn(world, a.arch, mu=True)
                torch.cuda.synchronize(); t_fast = time.perf_counter() - t0
        finally:
            TF._ref.teacher_actions = orig_ref
        R, F = H.labels_record(lab_r), H.labels_record(lab_f)
        calls_equal = tr_ref.calls == tr_fast.calls
        sds_equal = len(tr_ref.sds) == len(tr_fast.sds) and all(
            torch.equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(tr_ref.sds, tr_fast.sds))
        maxdiff = 0.
        if not calls_equal and len(tr_ref.calls) == len(tr_fast.calls):
            import struct
            f = lambda b: [struct.unpack('f', struct.pack('i', v))[0] for v in b]
            for x, y in zip(tr_ref.calls, tr_fast.calls):
                if x[:2] == y[:2]:
                    maxdiff = max([maxdiff] + [abs(u - v) for u, v in zip(f(x[2]) + f(x[3]), f(y[2]) + f(y[3]))])
        if mode == 'eager' and TF.DEBUG_SLOTS is not None:
            slots = TF.DEBUG_SLOTS; TF.DEBUG_SLOTS = None
            ties = near = contested = 0
            for rates_, pfs_, req_, best_ in slots:
                passing = [pfs_[i] for i in range(len(rates_)) if not rates_[i] <= req_]
                if len(passing) >= 2:
                    contested += 1
                    srt = sorted(passing, reverse=True)
                    ties += srt[0] == srt[1]
                    near += 0 < srt[0] - srt[1] <= 1e-6 * max(abs(srt[0]), 1e-30)
            tie_stats = dict(slots=len(slots), contested_slots=contested, exact_top_ties=ties, near_top_ties_rel1e6=near,
                             slots_no_passing_candidate=sum(1 for r_, p_, q_, b_ in slots if b_ is None))
        res[mode] = dict(labels_equal=H.same_labels(R, F), stats_equal=st_r == st_f, score_calls_equal=calls_equal,
                         sds_results_equal=sds_equal, max_abs_score_diff=maxdiff, seconds=t_fast,
                         fallback=fallbacks['n'] > fb0,
                         exact=H.same_labels(R, F) and st_r == st_f and calls_equal and sds_equal)
    row = dict(tie_stats=locals().get('tie_stats'), tti=t, evaluations=st_r['reported_group_evaluations'], score_calls=len(tr_ref.calls), ref_s=t_ref, modes=res,
               nonzero_assignments=sum(int(((v['allocation_actions'] if isinstance(v, dict) else v) > 0).sum()) for v in lab_r.values()),
               retries=sum(len(world.net.states[c].retry_reservations) for c in range(p.active_cells)),
               available_rbgs=sum(int((world.net.states[c].tensors.rbg[:, 2] > .5).sum()) for c in range(p.active_cells)))
    rows.append(row)
    print(f"t={t:2d} evals={row['evaluations']:5d} ref={t_ref:6.2f}s " + ' '.join(
        f"{m}:exact={v['exact']} {v['seconds']:.2f}s({t_ref/max(v['seconds'],1e-9):.1f}x)" for m, v in res.items()) +
        f" retries={row['retries']} assign={row['nonzero_assignments']}", flush=True)
    with torch.no_grad():
        world.policy_step(a.arch, actor, greedy=False, forced_actions=lab_r)
out = dict(mode=a.mode, arch=a.arch, cells=a.cells, users=a.users, seed=a.seed, protocol_over=over, rows=rows, fallbacks=fallbacks['n'],
           all_exact={m: all(r['modes'][m]['exact'] for r in rows) for m in rows[0]['modes']},
           total_score_calls=sum(r['score_calls'] for r in rows), total_evaluations=sum(r['evaluations'] for r in rows),
           ref_seconds=sum(r['ref_s'] for r in rows),
           mode_seconds={m: sum(r['modes'][m]['seconds'] for r in rows) for m in rows[0]['modes']})
name = a.out or f"parity_{a.mode}_{a.arch}_c{a.cells}_u{a.users}_s{a.seed}{a.tag}.json"
(H.OUT / name).write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != 'rows'}))
