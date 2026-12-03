#!/usr/bin/env python3
"""Stage 7: X-A padded (native 21-cell X prefix critic) vs site-local (3-cell) update, frozen integrated X tree,
X_native.json with active_cells = temporal.active_cells = 3, users = 40; full ref_b0 learner state (actor, X critic,
optimizers). X-A's own critic (XPhysicalPrefixValue, unit 1024, zero cold-prior heads) is used in both arms.
Arms as in prefix_local_bench.py: --collect, --arm padded|local|isolate, --scramble."""
import argparse, copy, copyreg, hashlib, json, os, sys, time, types
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--fixture', required=True); ap.add_argument('--out', default=None)
ap.add_argument('--collect', action='store_true'); ap.add_argument('--arm', default=None, choices=['padded', 'local', 'isolate']); ap.add_argument('--scramble', action='store_true')
a = ap.parse_args()
H = Path.home(); X = H / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import integrated_training as IT, prefix_training as PT
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
from oran_scheduler.rl import phase6_r_actor as RA
from run_phase4_portfolio_world_smoke import ACTORS
import site_local as SL
SITE = SL.SITE; dev = 'cuda:0'
cfg = json.loads((X / 'configs/temporal/X_native.json').read_text())
cfg['active_cells'] = 3; cfg['temporal'] = dict(cfg['temporal'], active_cells=3, users=40)
SNAP = H / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/ref_b0/checkpoint.pt'
saved = unpack(torch.load(SNAP, map_location='cpu', weights_only=False))
sha = lambda sd: hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in sd.values())).hexdigest()


def fresh():
    bootstrap(cfg['seed'], 'X')
    actor = ACTORS['X']().to(dev); L = IndependentLearner('X', actor, cfg); L.load_state_dict(saved['learner'])
    if 'rng' in saved: restore_rng(saved['rng'])
    d = WServiceDualController(); d.load_state_dict(saved['duals'])
    return L, d


FX = Path(a.fixture)
if a.collect:
    L, duals = fresh(); L.prepare_collection(); cs = cfg['seed'] + 1009 * 91
    torch.cuda.synchronize(); t = time.perf_counter()
    row, tr, frames = collect_temporal('X', L.actor, TemporalProtocol(**cfg['temporal']), layout_seed=cfg['seed'], cohort_seed=cs, prices=duals.snapshot(), version=duals.version, device=dev, frames=True)
    torch.cuda.synchronize(); el = time.perf_counter() - t
    torch.save(dict(trajectory=tr, frames=frames, duals=duals.snapshot(), cohort_seed=cs, world_active_cells=3, collection_s=el), FX)
    print(json.dumps(dict(collected=str(FX), collection_sionna_s=el, records=sum(len(r.actors) for r in tr.records)))); sys.exit(0)
fx = torch.load(FX, map_location='cpu', weights_only=False)
tr, frames, duals = fx['trajectory'], fx['frames'], fx['duals']
site_tr = replace(tr, records=tuple(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}) for r in tr.records))
if a.scramble:
    g = torch.Generator().manual_seed(4321); recs = []
    for r in site_tr.records:
        fb = r.feedback.clone(); fb[3:] = torch.rand(fb[3:].shape, generator=g, dtype=fb.dtype) * 10; extra = {}
        if getattr(r, 'ue_feedback', None) is not None:
            u = r.ue_feedback.clone(); u[3:] = torch.rand(u[3:].shape, generator=g, dtype=u.dtype) * 100; extra['ue_feedback'] = u
        recs.append(replace(r, feedback=fb, **extra))
    site_tr = replace(site_tr, records=tuple(recs)); sf = []
    for f in frames:
        cells = list(f.cells)
        for c in range(3, 21): cells[c] = replace(cells[c], ue=torch.rand(cells[c].ue.shape, generator=g))
        feats = f.links.features.clone(); m = torch.ones(21, 21, dtype=torch.bool); m[:3, :3] = False
        feats[m] = torch.rand(int(m.sum()), feats.shape[-1], generator=g); sf.append(replace(f, cells=tuple(cells), links=replace(f.links, features=feats)))
    frames = tuple(sf); duals = duals.clone(); duals[3:] = torch.rand(duals[3:].shape, generator=g, dtype=duals.dtype)
frames3 = tuple(SL.local_frame(f) for f in frames)
L, _ = fresh(); L.prepare_collection()
CALLS = dict(n=0); _enc = RA.REncoderE64.forward
def enc(self, *x, **k):
    CALLS['n'] += 1; return _enc(self, *x, **k)
RA.REncoderE64.forward = enc
T = {}
def timed(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try: return fn(*x, **k)
        finally: torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
res = dict(label='site-local learner benchmark (isolated three-cell world records)', arch='X-A', arm=a.arm, scramble=a.scramble, checkpoint=str(SNAP),
           records=sum(len(r.actors) for r in site_tr.records), slots=len(site_tr.records))
torch.cuda.reset_peak_memory_stats(); entropy = .001 * max(0., 1 - L.world_ttis / 200000)
if a.arm == 'padded':
    for n, l in (('freeze_prefix_batch', 'critic_freeze'), ('prefix_ppo_epochs', 'actor_ppo'), ('fit_prefix_values', 'critic_fit')): timed(IT, n, l)
    torch.cuda.synchronize(); t0 = time.perf_counter(); upd = L.update(site_tr, frames, duals, cohort_seed=fx['cohort_seed']); torch.cuda.synchronize()
    res['update_s'] = time.perf_counter() - t0; res['encoder_calls_total'] = CALLS['n']
elif a.arm == 'local':
    torch.cuda.synchronize(); t0 = time.perf_counter(); reference = copy.deepcopy(L.actor).eval().requires_grad_(False)
    CALLS['n'] = 0; t = time.perf_counter(); batch = SL.freeze_local(site_tr, frames3, L.critic, duals[list(SITE)], trace_lambda=cfg['gae_lambda'], unit=L.critic.scale); torch.cuda.synchronize(); T['critic_freeze'] = time.perf_counter() - t; res['freeze_encoder_calls'] = CALLS['n']
    t = time.perf_counter(); actor = PT.prefix_ppo_epochs(L.actor, reference, L.optimizers['actor'], batch, epochs=cfg['epochs'], entropy_coefficient=entropy); torch.cuda.synchronize(); T['actor_ppo'] = time.perf_counter() - t
    CALLS['n'] = 0; t = time.perf_counter(); critic = SL.fit_local(L.critic, L.optimizers['critic'], batch, epochs=cfg['epochs'], unit=L.critic.scale); torch.cuda.synchronize(); T['critic_fit'] = time.perf_counter() - t; res['fit_encoder_calls'] = CALLS['n']
    L.version += 1; L.world_ttis += len(frames3); res['update_s'] = time.perf_counter() - t0
    upd = dict(actor=actor, critic=critic); res['fit_rows_per_epoch'] = critic[0]['rows']; res['advantage_scale'] = batch.advantage_scale; res['examples'] = len(batch.examples)
elif a.arm == 'isolate':
    batch = SL.freeze_local(site_tr, frames3, L.critic, duals[list(SITE)], trace_lambda=cfg['gae_lambda'], unit=L.critic.scale)
    st = copy.deepcopy(L.critic.state_dict()); ost = copy.deepcopy(L.optimizers['critic'].state_dict()); out = {}
    def pf(t, prefix):
        return L.critic(frames[t].to(dev), prefix.to(dev))[list(SITE)], frames3[t].to(dev)
    for name, fw in (('padded_forward', pf), ('compact_forward', None)):
        L.critic.load_state_dict(st); L.optimizers['critic'].load_state_dict(copy.deepcopy(ost)); CALLS['n'] = 0
        torch.cuda.synchronize(); t = time.perf_counter(); rep = SL.fit_local(L.critic, L.optimizers['critic'], batch, epochs=cfg['epochs'], unit=L.critic.scale, forward=fw); torch.cuda.synchronize()
        out[name] = dict(fit_s=time.perf_counter() - t, encoder_calls=CALLS['n'], rows=rep[0]['rows'], epochs=len(rep), losses=[r['loss'] for r in rep])
    res['isolation'] = out; upd = {}
if a.arm in ('padded', 'local'):
    res['stages'] = dict(T); res['peak_gpu_MiB'] = torch.cuda.max_memory_allocated() / 2**20
    rows = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
    res['actor_steps'] = [dict(accepted=r.get('accepted'), reason=r.get('reason')) for r in rows]; res['critic_rows'] = len(upd.get('critic') or [])
    res['actor_sha256'] = sha(L.actor.state_dict()); res['critic_sha256'] = sha(L.critic.state_dict())
res['local_counters'] = dict(critic_rows=SL.COUNTERS['critic_rows'], cells_per_row=sorted(SL.COUNTERS['cells_per_row']))
if a.out: Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, default=str))
