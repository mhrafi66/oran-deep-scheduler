#!/usr/bin/env python3
"""Runs the native scripts/run_rwt_pilot.py unchanged (same argv) with CUDA-synchronised in-memory stage timers
(no source edits). Writes <output>/stage_timing.jsonl: one row per cohort plus one per checkpoint save.
learner_s = imitation + teacher value warm start + actor_update (freeze, actor PPO / V-MPO, critic fit)."""
import json, os, runpy, sys, time
from pathlib import Path
SRC = Path(os.environ['CAMPAIGN_SOURCE']).resolve(); sys.path[:0] = [str(SRC / 'src'), str(SRC / 'scripts')]
import torch
from oran_scheduler.rl.portfolio.rwt import runtime as RT, learner as RL
from oran_scheduler.rl.portfolio.rwt import diagnostics as DG
out = Path(sys.argv[sys.argv.index('--output') + 1]); T = {}; LOG = out / 'stage_timing.jsonl'
def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
def wrap(owner, name, label_fn):
    fn = getattr(owner, name)
    def w(*a, **k):
        sync(); t = time.perf_counter()
        try: return fn(*a, **k)
        finally: sync(); l = label_fn(a, k); T[l] = T.get(l, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
wrap(RT, 'collect', lambda a, k: 'teacher_collection_s' if k.get('origin') == 'teacher_demonstration_data' else ('eval_collection_s' if k.get('origin') == 'evaluation' else 'actor_collection_s'))
for n in ('imitate', 'teacher_values', 'actor_update'): wrap(RL.RWTLearner, n, lambda a, k, n=n: f'learner_{n}_s')
for n in ('freeze_prefix_batch', 'prefix_ppo_epochs', 'fit_prefix_values'):
    if hasattr(RL, n): wrap(RL, n, lambda a, k, n=n: f'in_actor_update.{n}_s')
wrap(DG, 'preference_probe', lambda a, k: 'probe_s')
_cohort, _save = RT.Pilot.cohort, RT.Pilot.save
def cohort(self, output):
    T.clear(); sync(); t = time.perf_counter(); row = _cohort(self, output); sync()
    r = dict(kind='cohort', cohort=row['cohort'], phase=row['phase'].get('name'), teacher_episodes=row['phase'].get('teacher_episodes'),
             cohort_wall_s=time.perf_counter() - t, **T, main_ttis=self.learner.world_ttis, teacher_ttis=self.teacher_ttis)
    r['learner_s'] = sum(v for k, v in T.items() if k.startswith('learner_'))
    with LOG.open('a') as f: f.write(json.dumps(r) + '\n')
    return row
def save(self, path):
    t = time.perf_counter(); res = _save(self, path)
    with LOG.open('a') as f: f.write(json.dumps(dict(kind='save', path=str(path), save_s=time.perf_counter() - t, bytes=Path(path).stat().st_size)) + '\n')
    return res
RT.Pilot.cohort, RT.Pilot.save = cohort, save
mods = {m: getattr(sys.modules[m], '__file__', None) for m in ('oran_scheduler.rl.portfolio.rwt.runtime', 'oran_scheduler.rl.portfolio.rwt.learner')}
assert all(str(SRC) in (v or '') for v in mods.values()), mods
sys.argv = [str(SRC / 'scripts/run_rwt_pilot.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
