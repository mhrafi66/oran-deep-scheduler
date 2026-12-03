#!/usr/bin/env python3
"""Bitwise comparison of two campaign checkpoints (X checkpoint_v2 payloads or RWT Pilot checkpoints), plus optional
per-cohort actor step files. Only wall-clock fields ('seconds', '*_s' timers) may differ. Exit 0 = identical."""
import argparse, json, sys
from pathlib import Path
import torch
ap = argparse.ArgumentParser(); ap.add_argument('a'); ap.add_argument('b'); ap.add_argument('--steps', nargs='*', default=[])
ap.add_argument('--out'); ap.add_argument('--source', required=True); x = ap.parse_args()
sys.path[:0] = [str(Path(x.source) / 'src')]
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
WALL = {'seconds'}
BOOK = {'checkpointed'}   # driver bookkeeping added to the in-memory report AFTER its own checkpoint (x_replicate_train.py)
book = []
diffs, n = [], dict(tensors=0, scalars=0)
def cmp(u, v, p):
    if isinstance(u, torch.Tensor) or isinstance(v, torch.Tensor):
        n['tensors'] += 1
        if not (isinstance(u, torch.Tensor) and isinstance(v, torch.Tensor) and u.dtype == v.dtype and u.shape == v.shape and torch.equal(u, v)): diffs.append(p)
    elif isinstance(u, dict) and isinstance(v, dict):
        extra = set(u) ^ set(v)
        if extra - BOOK: diffs.append(p + ' keys ' + str(extra - BOOK))
        if extra & BOOK: book.append(p + ' bookkeeping key ' + str(extra & BOOK))
        for k in set(u) & set(v):
            if k in WALL or k in BOOK: continue
            cmp(u[k], v[k], f'{p}.{k}')
    elif isinstance(u, (list, tuple)) and isinstance(v, (list, tuple)):
        if len(u) != len(v): diffs.append(p + f' len {len(u)}!={len(v)}')
        for i, (s, t) in enumerate(zip(u, v)): cmp(s, t, f'{p}[{i}]')
    elif hasattr(u, '__dataclass_fields__') and type(u) is type(v):
        cmp(vars(u), vars(v), p)
    else:
        n['scalars'] += 1
        if u != v and not (u != u and v != v): diffs.append(f'{p}: {u!r} != {v!r}')
load = lambda f: unpack(torch.load(f, map_location='cpu', weights_only=False))
A, B = load(x.a), load(x.b); cmp(A, B, 'checkpoint')
for s in x.steps:
    cmp(torch.load(Path(x.a).parent / 'steps' / s, map_location='cpu'), torch.load(Path(x.b).parent / 'steps' / s, map_location='cpu'), 'steps/' + s)
learner = A.get('learner', {})
opt = {k: [int(st['step']) for st in o['state'].values()][:1] for k, o in (learner.get('optimizers') or {}).items()}
rep = A.get('reports') or []
summary = dict(a=x.a, b=x.b, identical=not diffs, bookkeeping_only_differences=book, differing_paths=diffs[:50], n_differences=len(diffs), compared=n,
               next_cohort=(A.get('next_cohort'), B.get('next_cohort')), optimizer_steps=opt,
               version=learner.get('version'), world_ttis=learner.get('world_ttis'),
               per_cohort=[dict(cohort=r.get('cohort'), timely=r.get('timely_bytes'), offered=r.get('offered_bytes'), assigned=r.get('assignments'),
                                actor=[(s.get('accepted'), s.get('reason')) for s in (r['update'].get('actor') or []) if isinstance(s, dict)],
                                credit={k: v for k, v in (r['update'].get('x_credit') or {}).items() if not isinstance(v, (list, dict))})
                           for r in rep])
txt = json.dumps(summary, indent=1, default=str); print(txt)
if x.out: Path(x.out).write_text(txt)
sys.exit(0 if not diffs else 1)
