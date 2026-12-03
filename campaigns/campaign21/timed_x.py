#!/usr/bin/env python3
"""Runs the native scripts/x_replicate_train.py unchanged (same argv) with CUDA-synchronised stage timers (no source
edits). Appends one row per cohort to <run-dir>/stage_timing.jsonl."""
import json, os, runpy, sys, time
from pathlib import Path
SRC = Path(sys.argv[sys.argv.index('--source') + 1]).resolve(); sys.path[:0] = [str(SRC / 'scripts'), str(SRC / 'src'), str(SRC)]
import torch
from oran_scheduler.rl.portfolio import integrated_training as IT, checkpoint_v2 as CK, temporal_collection as TC
run = Path(sys.argv[sys.argv.index('--run-dir') + 1]); T = {}; LOG = run / 'stage_timing.jsonl'
def sync(): torch.cuda.is_available() and torch.cuda.synchronize()
def wrap(owner, name, label):
    fn = getattr(owner, name)
    def w(*a, **k):
        sync(); t = time.perf_counter()
        try: return fn(*a, **k)
        finally: sync(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
wrap(TC.TemporalWorld, '__init__', 'collection_world_init_s'); wrap(TC.TemporalWorld, 'policy_step', 'collection_policy_steps_s')
for n in ('freeze_prefix_batch', 'prefix_ppo_epochs', 'fit_prefix_values', 'pooled_prefix_ppo_epochs'):
    if hasattr(IT, n): wrap(IT, n, f'in_update.{n}_s')
_upd = IT.IndependentLearner.update
def update(self, *a, **k):
    sync(); t = time.perf_counter(); r = _upd(self, *a, **k); sync(); T['learner_update_s'] = time.perf_counter() - t; return r
IT.IndependentLearner.update = update
_save = CK.save_checkpoint
def save(path, **k):
    t = time.perf_counter(); r = _save(path, **k); T['save_s'] = time.perf_counter() - t
    with LOG.open('a') as f: f.write(json.dumps(dict(kind='cohort', next_cohort=k.get('next_cohort'), world_ttis=k['learner'].world_ttis, **T)) + '\n')
    T.clear(); return r
CK.save_checkpoint = save
sys.argv = [str(SRC / 'scripts/x_replicate_train.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
