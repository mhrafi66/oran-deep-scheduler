#!/usr/bin/env python3
"""Bounded end-to-end training compatibility: reference vs fast teacher through the PRODUCTION collection + imitation.

For each architecture: identical checkpointed learner state (actor, critic, optimizers) and identical global RNG state;
run rwt.collection.collect(arch, actor, protocol, origin='teacher_demonstration_data', teacher='MU-PF') once with the
reference teacher_actions and once with the fast teacher (collection.teacher_actions swapped in memory), then
learner.imitate(data, factor=1.0) (config imitation_steps). Compared bitwise: every trajectory record's native trace
(actions, legal masks, old log-probabilities, genuine flags), forced-retry sets, public frames, the full metrics dict
(allocations, decisions, grants, feedback, ledger), RNG state after collection, imitation loss / gradient norm rows,
every actor parameter and every optimizer-state tensor after the update. 2 active cells of the 21-cell world, 16 TTIs
(bounded; the 15-cell training geometry is used in the benchmark).
"""
import argparse, copy, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

ap = argparse.ArgumentParser()
ap.add_argument('--archs', default='R,W,T'); ap.add_argument('--cells', type=int, default=2)
ap.add_argument('--seed', type=int, default=73200001); ap.add_argument('--mode', default='graph', choices=['eager', 'graph'])
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.rwt import collection as COL, teacher_fast as TF
from oran_scheduler.rl.portfolio.rwt.learner import RWTLearner
from oran_scheduler.rl.portfolio.rwt.runtime import make_actor
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import capture_rng, restore_rng


def tensors_equal(x, y):
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x.cpu(), y.cpu()))
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(tensors_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return isinstance(y, (list, tuple)) and len(x) == len(y) and all(tensors_equal(u, v) for u, v in zip(x, y))
    if hasattr(x, '__dataclass_fields__'):
        return type(x) is type(y) and all(tensors_equal(getattr(x, f), getattr(y, f)) for f in x.__dataclass_fields__)
    return x == y


def run(arch, payload, teacher_fn, rng):
    cfg = payload['contract']['config']
    p = TemporalProtocol(**{**cfg['temporal'], 'active_cells': a.cells})
    actor = make_actor(arch, 'cuda:0')
    learner = RWTLearner(arch, actor, cfg)
    # deep copy: Optimizer.load_state_dict keeps Adam's CPU 'step' tensors ALIASED to the loaded dict and opt.step()
    # increments them in place, which would silently advance the shared in-memory payload between runs.
    learner.load_state_dict(copy.deepcopy(payload['learner']))
    restore_rng(rng)
    orig = COL.teacher_actions
    COL.teacher_actions = teacher_fn
    try:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        data = COL.collect(arch, learner.actor, p, seed=a.seed, layout_seed=a.seed + 1, prices=payload['prices'],
                           device='cuda:0', origin='teacher_demonstration_data', teacher=cfg['teacher'])
        torch.cuda.synchronize(); t_collect = time.perf_counter() - t0
    finally:
        COL.teacher_actions = orig
    rng_after = capture_rng()
    rows = learner.imitate(data, factor=1.0)
    state = dict(actor={k: v.detach().cpu().clone() for k, v in learner.actor.state_dict().items()},
                 opt=copy.deepcopy(learner.optimizers['imitation'].state_dict()))
    return data, rng_after, rows, state, t_collect


report = dict(mode=a.mode, cells=a.cells, seed=a.seed, archs={})
fast_fn = TF.teacher_actions_graph if a.mode == 'graph' else TF.teacher_actions_fast
for arch in a.archs.split(','):
    payload = torch.load(H.CHECKPOINTS[arch], map_location='cpu', weights_only=True)
    payload = unpack(payload) if 'learner' not in payload else payload
    rng0 = capture_rng()
    d_r, rng_r, rows_r, st_r, t_r = run(arch, payload, COL.teacher_actions, rng0)
    d_f, rng_f, rows_f, st_f, t_f = run(arch, payload, fast_fn, rng0)
    _, _, rows_c, st_c, _ = run(arch, payload, COL.teacher_actions, rng0)   # control: reference vs reference
    control = dict(imitation_rows_identical=rows_r == rows_c, actor_parameters_identical=tensors_equal(st_r['actor'], st_c['actor']),
                   optimizer_state_identical=tensors_equal(st_r['opt'], st_c['opt']))
    m_r = {k: v for k, v in d_r.metrics.items()}
    m_f = {k: v for k, v in d_f.metrics.items()}
    recs_equal = len(d_r.trajectory.records) == len(d_f.trajectory.records) and all(
        tensors_equal(x.feedback, y.feedback) and x.tti_index == y.tti_index and x.actors.keys() == y.actors.keys() and all(
            tensors_equal(x.actors[c].native_trace, y.actors[c].native_trace) and tensors_equal(x.actors[c].old_components, y.actors[c].old_components)
            and tensors_equal(x.actors[c].genuine, y.actors[c].genuine) and x.actors[c].forced_retry_ues == y.actors[c].forced_retry_ues
            and tensors_equal(x.actors[c].observation, y.actors[c].observation)
            for c in x.actors) for x, y in zip(d_r.trajectory.records, d_f.trajectory.records))
    entry = dict(
        teacher_evaluations=m_r['reported_group_evaluations'],
        collection_seconds_reference=t_r, collection_seconds_fast=t_f,
        metrics_identical=m_r == m_f, allocation_sha256_equal=m_r['allocation_sha256'] == m_f['allocation_sha256'],
        trajectory_records_identical=recs_equal, frames_identical=tensors_equal(list(d_r.frames), list(d_f.frames)),
        rng_after_collection_identical=tensors_equal(rng_r, rng_f),
        imitation_rows_identical=rows_r == rows_f, imitation_rows=rows_r,
        actor_parameters_identical=tensors_equal(st_r['actor'], st_f['actor']),
        optimizer_state_identical=tensors_equal(st_r['opt'], st_f['opt']),
        reference_vs_reference_control=control,
        timely_fraction=m_r['timely_fraction'], scheduled_transport_blocks=m_r['scheduled_transport_blocks'])
    entry['all_identical'] = all(entry[k] for k in ('metrics_identical', 'trajectory_records_identical', 'frames_identical',
                                                     'rng_after_collection_identical', 'imitation_rows_identical',
                                                     'actor_parameters_identical', 'optimizer_state_identical'))
    report['archs'][arch] = entry
    print(arch, json.dumps({k: v for k, v in entry.items() if k != 'imitation_rows'}), flush=True)
(H.OUT / f'train_compat_{a.mode}.json').write_text(json.dumps(report, indent=1, default=str))
