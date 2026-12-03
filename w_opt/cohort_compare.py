#!/usr/bin/env python3
"""Closed-loop comparison of the baseline vs optimized R warm cohort (same Pilot entry point, seed, GPU).

Expected: teacher episodes and actor collection are independent of the critic (teacher-forced data; the actor is
updated only by imitation, which is unchanged) and the CIR cache is value/RNG-neutral -> collection metrics,
timely fraction, imitation rows and the RNG saved in the checkpoint must be IDENTICAL. The critic weights (shared
mode, near-exact) and the actor after PPO (advantages from the bitwise freeze, but PPO runs after the near-exact
warm-start critic) are reported with max/relative differences.
"""
import copyreg, json, sys, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack

R = ROOT / 'w_opt/runs/run_20261124T2215'


def ck(tag):
    return unpack(torch.load(R / f'cohort_{tag}_W/cohort_001.pt', map_location='cpu', weights_only=True))


def flat(x, p=''):
    if isinstance(x, torch.Tensor):
        yield p, x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from flat(x[k], f'{p}/{k}')
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat(v, f'{p}[{i}]')
    else:
        yield p, x


def compare(a, b):
    fa, fb = dict(flat(a)), dict(flat(b))
    diff, maxabs, num, den = [], 0., 0., 0.
    for k in fa:
        x, y = fa[k], fb.get(k)
        if isinstance(x, torch.Tensor):
            if not (isinstance(y, torch.Tensor) and x.shape == y.shape and torch.equal(x, y)):
                diff.append(k)
                if isinstance(y, torch.Tensor) and x.shape == y.shape and x.is_floating_point():
                    d = (x.double() - y.double())
                    maxabs = max(maxabs, float(d.abs().max())); num += float(d.square().sum()); den += float(y.double().square().sum())
        elif x != y:
            diff.append(k)
    return dict(identical=not diff and fa.keys() == fb.keys(), differing=len(diff), first=diff[:5], max_abs=maxabs,
                l2_relative=(num ** .5) / max(den ** .5, 1e-300))


b, o = ck('reference'), ck('fast')
tb, to = json.load(open(R / 'cohort_reference_W/timing.json')), json.load(open(R / 'cohort_fast_W/timing.json'))
jb = {p.name: json.load(open(p)) for p in (R / 'cohort_reference_W').glob('*.json') if p.name.startswith(('teacher_', 'cohort_'))}
jo = {p.name: json.load(open(p)) for p in (R / 'cohort_fast_W').glob('*.json') if p.name.startswith(('teacher_', 'cohort_'))}
out = dict(
    rng_in_checkpoint=compare(b['rng'], o['rng']),
    teacher_episode_metrics_identical={k: jb[k]['metrics'] == jo[k]['metrics'] for k in sorted(jb) if k.startswith('teacher_')},
    imitation_rows_identical={k: jb[k]['imitation'] == jo[k]['imitation'] for k in sorted(jb) if k.startswith('teacher_')},
    actor_collection_metrics_identical=jb['cohort_000.json']['metrics'] == jo['cohort_000.json']['metrics'],
    timely_fraction=[tb['rows'][0]['timely_fraction'], to['rows'][0]['timely_fraction']],
    all_modules={k: compare(b['learner']['modules'][k], o['learner']['modules'][k]) for k in b['learner']['modules']},
    all_optimizers={k: compare(b['learner']['optimizers'][k], o['learner']['optimizers'][k]) for k in b['learner']['optimizers']},
    critic_weights=compare(b['learner']['modules']['critic'], o['learner']['modules']['critic']),
    critic_optimizer=compare(b['learner']['optimizers']['critic'], o['learner']['optimizers']['critic']),
    actor_weights_after_ppo=compare(b['learner']['modules']['actor'], o['learner']['modules']['actor']),
    actor_state_sha256=[tb['rows'][0]['actor_state_sha256'], to['rows'][0]['actor_state_sha256']],
    actor_update_rows_equal=jb['cohort_000.json']['update'] == jo['cohort_000.json']['update'],
    wall_minutes=[tb['rows'][0]['wall_seconds'] / 60, to['rows'][0]['wall_seconds'] / 60])
(R / 'cohort_compare.json').write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str)[:3000])
