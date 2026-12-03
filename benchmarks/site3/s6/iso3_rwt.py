#!/usr/bin/env python3
"""Isolated three-cell compute benchmark, R / T / W (RWT teacher-optimized tree, REFERENCE implementations).

Config: the validated long-run config (configs/rwt/fullscale/{r,t,w}_15cells_40ue_18prb_512cohorts.json) with ONLY
temporal.active_cells 15 -> 3 (users 40, 18 PRB, 16-TTI episodes unchanged). The runtime validate() rejects 3 cells
(scale schema requires 15/18; pilot schema requires users <= 16), so the Pilot wrapper is bypassed and its components
are called directly: RWTLearner(config) + rwt.collection.collect(TemporalProtocol(3 cells)). Nothing else changes.
Learner state (actor, critic, optimizers, version, replay RNG) is loaded strictly from the 15-cell long-run checkpoint.
Times (CUDA-synchronised): actor collection (Sionna + packets + actor), one teacher episode (teacher-label generation,
incl. Sionna), imitation (learner), actor_update stages (critic freeze / PPO or V-MPO / critic fit).
"""
import argparse, copy, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--arch', required=True, choices=['R', 'T', 'W']); ap.add_argument('--out', required=True)
ap.add_argument('--cells', type=int, default=3); a = ap.parse_args()
H = Path.home(); TREE = H / 'ORAN_RWT_Teacher_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.rwt import learner as RL, runtime as RT
from oran_scheduler.rl.portfolio.rwt.collection import collect
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
cfg = json.loads((TREE / f'configs/rwt/fullscale/{a.arch.lower()}_15cells_40ue_18prb_512cohorts.json').read_text())
cfg['temporal']['active_cells'] = a.cells
try:
    RT.validate(cfg); validate = 'accepted'
except ValueError as e:
    validate = f'REJECTED: {e}'
CK = H / 'oran-rwt-long-15cells-20261119T211737Z' / {'R': 'r/segment-0/cohort_001.pt', 'T': 't/segment-2/cohort_013.pt', 'W': 'w/segment-1/cohort_012.pt'}[a.arch]
bootstrap(cfg['seed'], a.arch)
dev = 'cuda:0'
learner = RL.RWTLearner(a.arch, RT.make_actor(a.arch, dev), cfg)
raw = torch.load(CK, map_location='cpu', weights_only=True); data = unpack(raw) if 'learner' not in raw else raw
try:
    learner.load_state_dict(data['learner']); load = 'loaded strictly (actor, critic, all optimizers, version, replay RNG)'
except Exception as e:
    load = f'FAILED: {type(e).__name__}: {e}'
if 'rng' in data: restore_rng(data['rng'])
prices = data['prices']
protocol = TemporalProtocol(**cfg['temporal'])
T = {}
def timed(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try: return fn(*x, **k)
        finally: torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
for n, l in (('freeze_prefix_batch', 'critic_freeze_values_targets_advantages'), ('prefix_ppo_epochs', 'actor_ppo'), ('fit_prefix_values', 'critic_fit'),
             ('w_adaptive_vmpo_step', 'actor_vmpo_steps'), ('make_w_physical_actor_batch', 'w_advantage_batch'), ('physical_boundary_gae', 'gae')):
    timed(RL, n, l)
timed(RL.RWTLearner, 'fit_w_values', 'critic_fit')
res = dict(label='isolated three-cell compute benchmark', arch=a.arch, tree=str(TREE), checkpoint=str(CK), config_keys=dict(temporal_active_cells=a.cells, users=cfg['temporal']['users'],
           prbs=cfg['temporal']['prbs'], epochs=cfg['epochs'], imitation_steps=cfg['imitation_steps'], teacher=cfg['teacher']),
           runtime_validate=validate, checkpoint_load=load, env={k: v for k, v in os.environ.items() if k.startswith('ORAN_')})
learner.prepare_collection()
# ---- one teacher episode + imitation (warm-phase cost; teacher labels generated in simulation)
torch.cuda.synchronize(); t = time.perf_counter()
tdata = collect(a.arch, learner.actor, protocol, seed=RT.seed_for(cfg, 'teacher', 999, 0), layout_seed=cfg['seed'], prices=prices, device=dev,
                origin='teacher_demonstration_data', teacher=cfg['teacher'])
torch.cuda.synchronize(); res['teacher_episode_generation_s'] = time.perf_counter() - t
torch.cuda.synchronize(); t = time.perf_counter(); imit = learner.imitate(tdata, factor=1.0); torch.cuda.synchronize(); res['imitation_s'] = time.perf_counter() - t
res['imitation_steps_rows'] = len(imit) if isinstance(imit, list) else imit
del tdata
# ---- actor collection (Sionna + packets + actor) and the native actor update
learner.prepare_collection()
torch.cuda.synchronize(); t = time.perf_counter()
d = collect(a.arch, learner.actor, protocol, seed=RT.seed_for(cfg, 'actor', 999), layout_seed=cfg['seed'], prices=prices, device=dev)
torch.cuda.synchronize(); res['actor_collection_sionna_s'] = time.perf_counter() - t
tr = d.trajectory
res['effective_cells'] = dict(actor_cells_recorded=sorted({c for r in tr.records for c in r.actors}), records=sum(len(r.actors) for r in tr.records), slots=len(tr.records),
                              feedback_rows=int(tr.records[0].feedback.shape[0]), frame_cells=(len(d.frames[0].cells) if hasattr(d.frames[0], 'cells') else str(type(d.frames[0]).__name__)))
fr = d.frames[0]
res['effective_cells']['frame_tensor_shapes'] = {k: list(v.shape) for k, v in vars(fr).items() if isinstance(v, torch.Tensor)} if hasattr(fr, '__dict__') else None
T.clear(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
upd = learner.actor_update(d, prices)
torch.cuda.synchronize(); res['actor_update_s'] = time.perf_counter() - t0
res['stages'] = dict(T); res['peak_gpu_MiB'] = torch.cuda.max_memory_allocated() / 2**20
res['actor_steps'] = [dict(accepted=r.get('accepted'), reason=r.get('reason')) for r in upd.get('actor', [])]
res['critic_rows'] = len(upd.get('critic') or [])
Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != 'env'}, default=str))
