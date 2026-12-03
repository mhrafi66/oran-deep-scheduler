#!/usr/bin/env python3
"""Isolated three-cell compute benchmark, X-A (X_native.json) and X-C (X_credit.json), frozen integrated X tree.

Config change only: active_cells = temporal.active_cells = 3, temporal.users = 40. campaign_contract.validate_config is
called first (its acceptance mode bounds users <= 16); then the driver's own components are used directly:
IndependentLearner(config) + collect_temporal(TemporalProtocol(config['temporal'])), exactly as run_phase4_integrated.py.
Checkpoint: full learner state from the 12-cohort pilot snapshot (ref_b0 for X-A, cand_b0 for X-C) if it loads strictly;
otherwise actor + optimizers only (reported)."""
import argparse, copy, copyreg, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--variant', required=True, choices=['XA', 'XC']); ap.add_argument('--out', required=True); a = ap.parse_args()
H = Path.home(); X = H / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import integrated_training as IT
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.campaign_contract import validate_config
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
from run_phase4_portfolio_world_smoke import ACTORS
cfg = json.loads((X / ('configs/temporal/X_native.json' if a.variant == 'XA' else 'configs/temporal/X_credit.json')).read_text())
cfg['active_cells'] = 3; cfg['temporal'] = dict(cfg['temporal'], active_cells=3, users=40)
try:
    validate_config(json.loads(json.dumps(cfg))); val = 'accepted'
except ValueError as e:
    val = f'REJECTED: {e}'
snap = H / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train' / ('ref_b0' if a.variant == 'XA' else 'cand_b0') / 'checkpoint.pt'
saved = unpack(torch.load(snap, map_location='cpu', weights_only=False))
bootstrap(cfg['seed'], 'X'); dev = 'cuda:0'
actor = ACTORS['X']().to(dev); learner = IndependentLearner('X', actor, cfg)
try:
    learner.load_state_dict(saved['learner']); load = 'full learner state loaded strictly'
except Exception as e:
    load = f'full state FAILED ({type(e).__name__}: {str(e)[:160]}); loaded actor + optimizers only'
    actor.load_state_dict(saved['learner']['modules']['actor'])
    for k, o in learner.optimizers.items():
        o.load_state_dict(copy.deepcopy(saved['learner']['optimizers'][k]))
    if 'critic' in learner.modules and 'critic' in saved['learner']['modules']:
        learner.critic.load_state_dict(saved['learner']['modules']['critic'])
    learner.world_ttis = saved['learner']['world_ttis']; learner.version = saved['learner']['version']
if a.variant == 'XC' and learner.x_credit_window is not None and learner.x_credit_window.history:
    shp = [tuple(h.shape) for h in learner.x_credit_window.history]
    if any(h[1] != 3 for h in shp):                     # smallest change: saved 2-cell credit history cannot index cell 2
        learner.x_credit_window.history = []; load += f'; saved credit-window history {shp} RESET (cell-count change) -> first cohort fills the window'
if 'rng' in saved: restore_rng(saved['rng'])
duals = WServiceDualController(); duals.load_state_dict(saved['duals'])
protocol = TemporalProtocol(**cfg['temporal'])
T = {}
def timed(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try: return fn(*x, **k)
        finally: torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
for n, l in (('freeze_prefix_batch', 'critic_freeze'), ('fit_prefix_values', 'critic_fit'), ('prefix_ppo_epochs', 'actor_ppo'), ('surrogate_gradient', 'diagnostic_surrogate_gradient')):
    timed(IT, n, l)
res = dict(label='isolated three-cell compute benchmark', variant=a.variant, config_keys=dict(active_cells=3, temporal_active_cells=3, users=40, prbs=18, epochs=cfg['epochs']),
           validate_config=val, checkpoint=str(snap), checkpoint_load=load, cohorts=[])
for k in ((0, 1) if a.variant == 'XC' else (0,)):
    learner.prepare_collection(); cs = cfg['seed'] + 1009 * (90 + k)
    torch.cuda.synchronize(); t = time.perf_counter()
    row, tr, frames = collect_temporal('X', actor, protocol, layout_seed=cfg['seed'], cohort_seed=cs, prices=duals.snapshot(), version=duals.version, device=dev, frames=True)
    torch.cuda.synchronize(); coll = time.perf_counter() - t
    T.clear(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    upd = learner.update(tr, frames, duals.snapshot(), cohort_seed=cs, dual_version=duals.version)
    torch.cuda.synchronize(); sec = time.perf_counter() - t0
    ar = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
    res['cohorts'].append(dict(cohort_seed=cs, collection_sionna_s=coll, update_s=sec, stages=dict(T), peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
                               actor_cells=sorted({c for r in tr.records for c in r.actors}), records=sum(len(r.actors) for r in tr.records), slots=len(tr.records),
                               genuine=sum(int(s.genuine.sum()) for r in tr.records for s in r.actors.values()), feedback_rows=int(tr.records[0].feedback.shape[0]),
                               frame_count=len(frames), actor_epochs=len(ar), accepted=[r.get('accepted') for r in ar], critic_rows=len(upd.get('critic') or []),
                               decision=(upd.get('x_gate') or {}).get('decision') if isinstance(upd.get('x_gate'), dict) else None, timely=row.get('timely_bytes'), offered=row.get('offered_bytes')))
    print(json.dumps(res['cohorts'][-1], default=str), flush=True)
Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != 'cohorts'}, default=str))
