#!/usr/bin/env python3
"""Compare two W learner replays (w_<tag>.json + endpoint_<tag>.pt): bitwise per quantity, first divergence.
usage: compare_w.py RUN_DIR FIXTURE_DIR REF_TAG OTHER_TAG [--out FILE]"""
import argparse, json, math
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('fx'); ap.add_argument('ref'); ap.add_argument('other'); ap.add_argument('--out')
a = ap.parse_args()
A = json.load(open(Path(a.run) / f'w_{a.ref}.json')); B = json.load(open(Path(a.run) / f'w_{a.other}.json'))
EA = torch.load(Path(a.fx) / f'endpoint_{a.ref}.pt', map_location='cpu', weights_only=False)
EB = torch.load(Path(a.fx) / f'endpoint_{a.other}.pt', map_location='cpu', weights_only=False)


def flat(x, p=''):
    if isinstance(x, torch.Tensor):
        yield p, x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from flat(x[k], f'{p}/{k}')
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat(v, f'{p}[{i}]')


def tcmp(x, y):
    fx, fy = dict(flat(x)), dict(flat(y)); diff = []; mx = 0.; num = den = 0.
    for k, u in fx.items():
        v = fy.get(k)
        if v is None or u.shape != v.shape or not torch.equal(u, v):
            diff.append(k)
            if v is not None and u.shape == v.shape and u.is_floating_point():
                d = u.double() - v.double(); mx = max(mx, float(d.abs().max())); num += float(d.square().sum()); den += float(v.double().square().sum())
    return dict(bitwise=not diff and fx.keys() == fy.keys(), differing=len(diff), first=diff[:3], max_abs=mx,
                l2_relative=math.sqrt(num) / max(math.sqrt(den), 1e-300))


out = dict(ref=a.ref, other=a.other, stage=A['stage'], impl=[A['impl'], B['impl']], reject_case=[A['reject_case'], B['reject_case']])
out['report_rows_equal'] = A['rows'] == B['rows']
if isinstance(A['rows'], dict):
    out['actor_rows'] = [dict(accepted=[x.get('accepted'), y.get('accepted')], equal=x == y,
                              kl_before=[x.get('reference_kl_before'), y.get('reference_kl_before')],
                              kl_after=[x.get('reference_kl_after'), y.get('reference_kl_after')],
                              eta_after=[x.get('eta_after'), y.get('eta_after')], alpha_after=[x.get('alpha_after'), y.get('alpha_after')],
                              elite=[x.get('elite_world_ttis'), y.get('elite_world_ttis')])
                         for x, y in zip(A['rows'].get('actor', []), B['rows'].get('actor', []))]
    out['critic_rows_equal'] = A['rows'].get('critic') == B['rows'].get('critic')
ga, gb = EA['grads'], EB['grads']
first = next((i for i, (x, y) in enumerate(zip(ga, gb)) if not all((u is None and v is None) or (u is not None and v is not None and torch.equal(u, v)) for u, v in zip(x, y))), None)
out['grads_before_clip'] = dict(count=[len(ga), len(gb)], all_bitwise=first is None and len(ga) == len(gb), first_unequal_clip_call=first)
for k in ('actor', 'critic', 'optimizers', 'prices', 'rng'):
    out[k] = tcmp(EA[k], EB[k])
out['bitwise_everything'] = (out['report_rows_equal'] and out['grads_before_clip']['all_bitwise']
                             and all(out[k]['bitwise'] for k in ('actor', 'critic', 'optimizers', 'prices', 'rng')))
out['timing'] = {t: dict(seconds=X['pure_learner_seconds'], stages=X['stages'], calls=X['calls'], peak_gpu_MiB=X['peak_gpu_MiB'])
                 for t, X in ((a.ref, A), (a.other, B))}
txt = json.dumps(out, indent=1, default=str)
if a.out:
    Path(a.out).write_text(txt)
print(json.dumps({k: v for k, v in out.items() if k != 'timing'}, default=str)[:1800])
