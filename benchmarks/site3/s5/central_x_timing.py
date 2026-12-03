#!/usr/bin/env python3
"""Fresh native CENTRAL (21-cell) learner timing on a captured 21-cell X cohort (16 TTIs, 336 cell decisions).
--mode xa : X-A native prefix PPO with the X prefix critic (X_native.json), actor = cand_b0 weights (behaviour of the data),
            critic = trained ref_b0 X-A critic; run in the given tree (use the validated bitwise graph critic tree + env).
--mode xc : X-C first-ACK credit learner over all 21 cells (X_credit.json, active_cells=21); cohort 0 fills the window.
Compute benchmark labels: X-A runs on X-C-behaviour data (its own behaviour data was not captured at 21 cells)."""
import argparse, copy, copyreg, hashlib, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--tree', required=True); ap.add_argument('--mode', required=True, choices=['xa', 'xc'])
ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
X = Path(a.tree)
for p in (X / 'scripts', X / 'src', X): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import integrated_training as IT
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
from run_phase4_portfolio_world_smoke import ACTORS
H = Path.home(); P = H / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train'
cand = unpack(torch.load(P / 'cand_b0/checkpoint.pt', map_location='cpu', weights_only=False))
cfg = json.loads((X / ('configs/temporal/X_native.json' if a.mode == 'xa' else 'configs/temporal/X_credit.json')).read_text())
cfg['temporal'] = dict(cfg['temporal'], active_cells=21, users=40); cfg['active_cells'] = 21
bootstrap(cfg['seed'], 'X')
actor = ACTORS['X']().to('cuda:0'); learner = IndependentLearner('X', actor, cfg)
actor.load_state_dict(cand['learner']['modules']['actor'])
learner.optimizers['actor'].load_state_dict(copy.deepcopy(cand['learner']['optimizers']['actor']))
if a.mode == 'xa':
    ref = unpack(torch.load(P / 'ref_b0/checkpoint.pt', map_location='cpu', weights_only=False))
    learner.critic.load_state_dict(ref['learner']['modules']['critic']); learner.optimizers['critic'].load_state_dict(copy.deepcopy(ref['learner']['optimizers']['critic']))
learner.world_ttis = cand['learner']['world_ttis']; learner.version = cand['learner']['version']
T = {}
def timed(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try: return fn(*x, **k)
        finally: torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
for n, l in (('freeze_prefix_batch', 'critic_freeze_values_targets_advantages'), ('fit_prefix_values', 'critic_fit'), ('prefix_ppo_epochs', 'actor_ppo'),
             ('surrogate_gradient', 'diagnostic_surrogate_gradient')):
    if hasattr(IT, n): timed(IT, n, l)
FX = Path(a.fixture); rows = []
for k in ((0, 1) if a.mode == 'xc' else (1,)):
    t = time.perf_counter(); d = torch.load(FX / f'cohort{k}_trajectory.pt', map_location='cpu', weights_only=False); load_s = time.perf_counter() - t
    tr = d['trajectory']; T.clear(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    upd = learner.update(tr, d['frames'], d['duals'], cohort_seed=d['cohort_seed'])
    torch.cuda.synchronize(); sec = time.perf_counter() - t0
    ar = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
    rows.append(dict(cohort=k, load_s_excluded=load_s, update_s=sec, stages=dict(T), records=sum(len(r.actors) for r in tr.records), slots=len(tr.records),
                     genuine=sum(int(s.genuine.sum()) for r in tr.records for s in r.actors.values()), epochs=len(ar), accepted=[r.get('accepted') for r in ar],
                     critic_rows=len(upd.get('critic') or []), peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
                     env={k2: v for k2, v in os.environ.items() if k2.startswith('ORAN_')}))
    print(json.dumps(rows[-1], default=str), flush=True)
Path(a.out).write_text(json.dumps(dict(mode=a.mode, tree=str(X), rows=rows), indent=1, default=str))
