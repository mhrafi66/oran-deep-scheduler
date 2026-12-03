#!/usr/bin/env python3
"""Real baseline: one production R/T warm-phase cohort (Pilot.cohort, the routine scripts/run_rwt_pilot.py drives),
15 cells x 40 UEs x 18 PRBs, MU-PF teacher via ORAN_RWT_TEACHER_IMPL (graph), with in-memory stage timers
(no source edits) and capture of the expensive critic workloads for offline replay.

Captured (e2e_opt/results/capture_<arch>/):
  freeze_<k>.pt  : inputs of every freeze_prefix_batch call (trajectory, frames, duals, trace_lambda, critic state, RNG)
  fit_<k>.pt     : inputs of every fit_prefix_values call (batch, epochs, critic + critic-optimizer state, RNG)
  ppo_<k>.pt     : inputs of the prefix PPO update (actor/reference/optimizer state, entropy coefficient), for the
                   'subsequent actor update' comparison
"""
import argparse, copy, json, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='R'); ap.add_argument('--cohorts', type=int, default=1)
ap.add_argument('--tag', default='baseline'); ap.add_argument('--capture', type=int, default=1)
ap.add_argument('--actor-only', action='store_true', help='one actor collection + actor_update (no teacher episodes)')
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copyreg, types
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))   # trajectories hold mappingproxy; captured as a plain (read-only use) dict
import torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
from oran_scheduler.rl.portfolio.rwt import runtime as RT, learner as L, collection as COL
from oran_scheduler.rl.portfolio import prefix_training as PT
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.utils.physical_rng import capture_rng

cfg_path = ROOT / f'configs/rwt/fullscale/{a.arch.lower()}_15cells_40ue_18prb_512cohorts.json'
config = json.loads(cfg_path.read_text())
OUT = ROOT / 'w_opt/runs/run_20261124T2215' / f'cohort_{a.tag}_{a.arch}'; OUT.mkdir(parents=True, exist_ok=False)
CAP = Path(os.environ.get('E2E_CAPTURE_DIR', '/tmp/e2e_capture')) / f'capture_{a.arch}'; CAP.mkdir(parents=True, exist_ok=True)
# captures go to node-local scratch: the home quota is nearly full
T = defaultdict(float); N = defaultdict(int); stack = []


def sync():
    torch.cuda.synchronize()


def timed(name, fn):
    def w(*args, **kw):
        sync(); t0 = time.perf_counter(); stack.append(name)
        try:
            return fn(*args, **kw)
        finally:
            sync(); stack.pop(); T[name] += time.perf_counter() - t0; N[name] += 1
    w.__wrapped__ = fn
    return w


counter = defaultdict(int)


def capture(kind, payload):
    if not a.capture:
        return
    k = counter[kind]; counter[kind] += 1
    t0 = time.perf_counter()
    try:
        torch.save(payload, CAP / f'{kind}_{k}.pt')
    except Exception as e:                       # never let diagnostics capture break the production cohort
        print(f'CAPTURE FAILED {kind}_{k}: {type(e).__name__}: {e}', flush=True)
    T['capture_io_excluded'] += time.perf_counter() - t0


ctx = dict(phase='?')
_freeze, _fit, _ppo = L.freeze_prefix_batch, L.fit_prefix_values, L.prefix_ppo_epochs


def freeze(trajectory, frames, critic, duals, *, trace_lambda=.95):
    capture('freeze', dict(phase=ctx['phase'], trajectory=trajectory, frames=frames, duals=duals, trace_lambda=trace_lambda,
                           critic=copy.deepcopy(critic.state_dict()), rng=capture_rng()))
    sync(); t0 = time.perf_counter()
    out = _freeze(trajectory, frames, critic, duals, trace_lambda=trace_lambda)
    sync(); T[f"freeze_prefix_batch[{ctx['phase']}]"] += time.perf_counter() - t0; N[f"freeze_prefix_batch[{ctx['phase']}]"] += 1
    return out


def fit(critic, optimizer, batch, *, epochs=1, loss_scale=1024.):
    capture('fit', dict(phase=ctx['phase'], batch=batch, epochs=epochs, loss_scale=loss_scale,
                        critic=copy.deepcopy(critic.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
                        rng=capture_rng()))
    sync(); t0 = time.perf_counter()
    out = _fit(critic, optimizer, batch, epochs=epochs, loss_scale=loss_scale)
    sync(); T[f"fit_prefix_values[{ctx['phase']}]"] += time.perf_counter() - t0; N[f"fit_prefix_values[{ctx['phase']}]"] += 1
    return out


def ppo(actor, reference, optimizer, batch, **kw):
    capture('ppo', dict(actor=copy.deepcopy(actor.state_dict()), reference=copy.deepcopy(reference.state_dict()),
                        optimizer=copy.deepcopy(optimizer.state_dict()), kw=kw, rng=capture_rng()))
    sync(); t0 = time.perf_counter()
    out = _ppo(actor, reference, optimizer, batch, **kw)
    sync(); T['prefix_ppo_epochs'] += time.perf_counter() - t0; N['prefix_ppo_epochs'] += 1
    return out


L.freeze_prefix_batch, L.fit_prefix_values, L.prefix_ppo_epochs = freeze, fit, ppo
_collect = RT.collect


def collect(*args, **kw):
    ctx['phase'] = 'teacher' if kw.get('origin') == 'teacher_demonstration_data' else 'actor'
    return timed(f"collect[{ctx['phase']}]", _collect)(*args, **kw)


RT.collect = collect
_teacher = COL.teacher_actions


def teacher(*args, **kw):
    return timed(f"teacher_actions[{ctx['phase']}{',shortlist_only' if kw.get('shortlist_only') else ''}]", _teacher)(*args, **kw)


teacher.__wrapped__ = _teacher
COL.teacher_actions = teacher
TemporalWorld.policy_step = timed('world.policy_step(PHY+packets+actor)', TemporalWorld.policy_step)
L.RWTLearner.imitate = timed('imitate', L.RWTLearner.imitate)
L.RWTLearner.teacher_values = timed('teacher_values(warmstart)', L.RWTLearner.teacher_values)
L.RWTLearner.actor_update = timed('actor_update', L.RWTLearner.actor_update)
import oran_scheduler.rl.portfolio.rwt.diagnostics as D
D.preference_probe = timed('preference_probe', D.preference_probe)

print('teacher impl:', COL.teacher_actions.__wrapped__.__module__, COL.teacher_actions.__wrapped__.__name__, flush=True)
t0 = time.perf_counter()
pilot = RT.Pilot(config, ROOT, 'cuda:0')
T['pilot_init'] = time.perf_counter() - t0
rows = []
for c in range(a.cohorts):
    phase = pilot.curriculum.phase()
    torch.cuda.reset_peak_memory_stats(); sync(); t0 = time.perf_counter(); p0 = time.process_time()
    if a.actor_only:
        learn = pilot.learner; learn.prepare_collection()
        data = RT.collect(learn.architecture, learn.actor, pilot.protocol, seed=RT.seed_for(config, 'actor', c),
                          layout_seed=config['seed'], prices=pilot.prices, device=pilot.device)
        upd = learn.actor_update(data, pilot.prices)
        row = dict(cohort=c, metrics=data.metrics, actor_state_sha256=None)
        pilot.curriculum.next_cohort += 1
    else:
        row = pilot.cohort(OUT)
    sync(); wall = time.perf_counter() - t0; cpu = time.process_time() - p0
    t1 = time.perf_counter()
    if not a.actor_only:
        pilot.save(OUT / f'cohort_{pilot.curriculum.next_cohort:03d}.pt')
    save_s = time.perf_counter() - t1
    rows.append(dict(cohort=row['cohort'], phase=phase, wall_seconds=wall - T['capture_io_excluded'], cpu_seconds=cpu,
                     checkpoint_save_seconds=save_s, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                     timely_fraction=row['metrics']['timely_fraction'], main_ttis=pilot.learner.world_ttis,
                     teacher_ttis=pilot.teacher_ttis, actor_state_sha256=row['actor_state_sha256'],
                     stages={k: dict(seconds=T[k], calls=N[k]) for k in sorted(T)}))
    print(json.dumps(rows[-1]), flush=True)
    T.clear(); N.clear()
import resource
(OUT / 'timing.json').write_text(json.dumps(dict(arch=a.arch, config=str(cfg_path), teacher_impl=os.environ.get('ORAN_RWT_TEACHER_IMPL'),
    warmstart_ran=bool(config['teacher_value_warmstart']), gpu=torch.cuda.get_device_name(0),
    peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=rows), indent=1))
