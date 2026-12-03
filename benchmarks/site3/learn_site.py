#!/usr/bin/env python3
"""Mode B -- learning alone for ONE three-cell site, X-C (cell-and-TTI first-ACK credit), on the captured site data.

Site learner = IndependentLearner('X') built from the X-C config with temporal.active_cells = 3 (credit cells = site
cells 0..2), actor + actor-Adam state from the pilot snapshot. Site-local trajectory: only cells 0..2's decision records
are kept. Cohort 0 fills the credit-window baseline (no update by design); cohort 1 performs the genuine PPO update.
Timed (CUDA-synchronised): full update, credit construction, surrogate-gradient diagnostic, PPO epochs, weight
publication (state_dict -> host -> atomic file). Excludes Sionna.
--perturb-remote: BOUNDARY TEST -- every remote cell's feedback rows (cells 3..20: reward/cost feedback and per-UE
ACK/deadline feedback) are replaced by random values; the site's own records and the RNG are unchanged. A site-local
learner must produce a bitwise-identical update.
"""
import argparse, copy, copyreg, hashlib, json, os, sys, time, types
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
ap = argparse.ArgumentParser(); ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--perturb-remote', action='store_true'); ap.add_argument('--publish-dir', default=None)
ap.add_argument('--repeat', type=int, default=1, help='repeat the genuine update from the snapshot state (concurrency load)')
a = ap.parse_args()
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import integrated_training as IT
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import bootstrap, capture_rng, restore_rng
from run_phase4_portfolio_world_smoke import ACTORS

SITE = (0, 1, 2); FX = Path(a.fixture); dev = 'cuda:0'
meta = json.loads((FX / 'capture_meta.json').read_text())
cfg = json.loads((X / 'configs/temporal/X_credit.json').read_text())
cfg_site = json.loads(json.dumps(cfg)); cfg_site['temporal']['active_cells'] = 3; cfg_site['active_cells'] = 3
saved = unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))


def make_learner():
    bootstrap(cfg['seed'], 'X')
    actor = ACTORS['X']().to(dev)
    learner = IndependentLearner('X', actor, cfg_site)
    actor.load_state_dict(saved['learner']['modules']['actor'])
    learner.optimizers['actor'].load_state_dict(copy.deepcopy(saved['learner']['optimizers']['actor']))
    learner.world_ttis = saved['learner']['world_ttis']; learner.version = saved['learner']['version']
    restore_rng(saved['rng']) if 'rng' in saved else None
    return actor, learner


def site_traj(tr, perturb):
    recs = []
    g = torch.Generator().manual_seed(1234)
    for r in tr.records:
        fb, ufb = r.feedback, r.ue_feedback
        if perturb:
            fb = fb.clone(); fb[3:] = torch.rand(fb[3:].shape, generator=g, dtype=fb.dtype) * 10
            if ufb is not None:
                ufb = ufb.clone(); ufb[3:] = torch.rand(ufb[3:].shape, generator=g, dtype=ufb.dtype) * 100
        recs.append(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}, feedback=fb, ue_feedback=ufb))
    out = replace(tr, records=tuple(recs))
    if perturb and getattr(tr, 'initialization_feedback', None) is not None:
        f0 = tr.initialization_feedback.clone(); f0[3:] = torch.rand(f0[3:].shape, generator=g, dtype=f0.dtype)
        out = replace(out, initialization_feedback=f0)
    return out


T = {}


def timed(owner, name, label):
    fn = getattr(owner, name)

    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try:
            return fn(*x, **k)
        finally:
            torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)


timed(IT, 'prefix_ppo_epochs', 'ppo_epochs')
timed(IT, 'surrogate_gradient', 'surrogate_gradient_diagnostic')
rows = []
for rep in range(a.repeat):
  actor, learner = make_learner()
  for k in range(len(meta['cohorts'])):
      d = torch.load(FX / f'cohort{k}_trajectory.pt', map_location='cpu', weights_only=False)
      tr = site_traj(d['trajectory'], a.perturb_remote)
      T.clear(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
      upd = learner.update(tr, d['frames'], d['duals'], cohort_seed=d['cohort_seed'])
      torch.cuda.synchronize(); sec = time.perf_counter() - t0
      tp = time.perf_counter()
      sd = {kk: v.detach().cpu().clone() for kk, v in learner.actor.state_dict().items()}
      if a.publish_dir:
          Path(a.publish_dir).mkdir(parents=True, exist_ok=True)
          tmp = Path(a.publish_dir) / f'.w{k}.tmp'; torch.save(sd, tmp); os.replace(tmp, Path(a.publish_dir) / 'weights.pt')
      pub = time.perf_counter() - tp
      actor_rows = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
      rows.append(dict(repeat=rep, cohort=k, wall_clock_end=time.time(), update_seconds=sec, publish_seconds=pub, stages=dict(T), peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
                       site_ttis=len(tr.records), decisions=sum(len(r.actors) for r in tr.records),
                       genuine_components=sum(int(s.genuine.sum()) for r in tr.records for s in r.actors.values()),
                       optimizer_steps=sum(1 for r in actor_rows if r.get('accepted') is not None), accepted=[r.get('accepted') for r in actor_rows],
                       gate=upd.get('x_gate', {}).get('decision') if isinstance(upd.get('x_gate'), dict) else None,
                       actor_sha256=hashlib.sha256(b''.join(v.numpy().tobytes() for v in sd.values())).hexdigest(),
                       update=json.loads(json.dumps(upd, default=str))))
      print(json.dumps({kk: v for kk, v in rows[-1].items() if kk != 'update'}, default=str), flush=True)
res = dict(fixture=str(FX), perturb_remote=a.perturb_remote, learner='X-C cell-and-TTI first-ACK credit, site cells 0..2', rows=rows,
           gpu=torch.cuda.get_device_name(0), slot_s=0.0005)
Path(a.out).write_text(json.dumps(res, indent=1, default=str))
