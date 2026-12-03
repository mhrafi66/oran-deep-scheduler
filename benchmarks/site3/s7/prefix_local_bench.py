#!/usr/bin/env python3
"""Stage 7: padded (native 21-cell critic) vs genuinely site-local (3-cell critic) prefix learner update for R or T
(RWT teacher-optimized tree, reference critic implementation). Same checkpoint, same saved site records, same seed.

--collect      : regenerate + save the fixture (Stage-6 isolated 3-active-cell protocol and actor seed, or --world 21 for a
                 capture with all 7 sites transmitting; the learner then sees only site 0's records).
--arm padded   : native RWTLearner.actor_update on the site trajectory (21-cell frames, mean over 21 cells).
--arm local    : site_local freeze/fit (3-cell frames, 3 site feedback/dual rows, mean over 3 cells) + unchanged prefix PPO.
--arm isolate  : compute isolation: critic fit on IDENTICAL local targets, padded forward (21 cells, rows 0-2 used)
                 vs compact forward (3 cells), from the same critic state; also freeze-value timing.
--scramble     : (local arm) replace every remote training field (remote feedback / per-UE rows, remote frame cells,
                 remote links, remote decisions) with random values before the update; local CSI untouched.
"""
import argparse, copy, copyreg, hashlib, json, os, sys, time, types
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
from dataclasses import replace
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='R', choices=['R', 'T']); ap.add_argument('--fixture', required=True); ap.add_argument('--out', default=None)
ap.add_argument('--collect', action='store_true'); ap.add_argument('--world', type=int, default=3)
ap.add_argument('--arm', default=None, choices=['padded', 'local', 'isolate']); ap.add_argument('--scramble', action='store_true')
a = ap.parse_args()
H = Path.home(); TREE = H / 'ORAN_RWT_Teacher_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.rwt import learner as RL, runtime as RT
from oran_scheduler.rl.portfolio.rwt.collection import collect
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio import prefix_training as PT
from oran_scheduler.rl import phase6_r_actor as RA
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng, capture_rng
import site_local as SL
SITE = SL.SITE; dev = 'cuda:0'
cfg = json.loads((TREE / f'configs/rwt/fullscale/{a.arch.lower()}_15cells_40ue_18prb_512cohorts.json').read_text())
cfg['temporal']['active_cells'] = 3
CK = H / 'oran-rwt-long-15cells-20261119T211737Z' / {'R': 'r/segment-0/cohort_001.pt', 'T': 't/segment-2/cohort_013.pt'}[a.arch]
sha = lambda sd: hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in sd.values())).hexdigest()


def fresh_learner():
    bootstrap(cfg['seed'], a.arch)
    L = RL.RWTLearner(a.arch, RT.make_actor(a.arch, dev), cfg)
    raw = torch.load(CK, map_location='cpu', weights_only=True); d = unpack(raw) if 'learner' not in raw else raw
    L.load_state_dict(d['learner']); restore_rng(d['rng'])
    return L, d['prices']


FX = Path(a.fixture)
if a.collect:
    L, prices = fresh_learner()
    proto = TemporalProtocol(**dict(cfg['temporal'], active_cells=a.world))
    L.prepare_collection()
    torch.cuda.synchronize(); t = time.perf_counter()
    d = collect(a.arch, L.actor, proto, seed=RT.seed_for(cfg, 'actor', 999), layout_seed=cfg['seed'], prices=prices, device=dev)
    torch.cuda.synchronize(); el = time.perf_counter() - t
    torch.save(dict(trajectory=d.trajectory, frames=d.frames, prices=prices, world_active_cells=a.world, collection_s=el, checkpoint=str(CK)), FX)
    print(json.dumps(dict(collected=str(FX), world_active_cells=a.world, collection_sionna_s=el, records=sum(len(r.actors) for r in d.trajectory.records))))
    sys.exit(0)

fx = torch.load(FX, map_location='cpu', weights_only=False)
tr, frames, prices = fx['trajectory'], fx['frames'], fx['prices']
site_tr = replace(tr, records=tuple(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}) for r in tr.records))
if a.scramble:
    g = torch.Generator().manual_seed(4321)
    recs = []
    for r in site_tr.records:
        fb = r.feedback.clone(); fb[3:] = torch.rand(fb[3:].shape, generator=g, dtype=fb.dtype) * 10
        extra = {}
        if getattr(r, 'ue_feedback', None) is not None:
            ufb = r.ue_feedback.clone(); ufb[3:] = torch.rand(ufb[3:].shape, generator=g, dtype=ufb.dtype) * 100; extra['ue_feedback'] = ufb
        recs.append(replace(r, feedback=fb, **extra))
    site_tr = replace(site_tr, records=tuple(recs))
    sf = []
    for f in frames:                                   # remote cells' public tensors and every link touching a remote cell
        cells = list(f.cells)
        for c in range(3, 21):
            cells[c] = replace(cells[c], ue=torch.rand(cells[c].ue.shape, generator=g))
        feats = f.links.features.clone(); m = torch.ones(21, 21, dtype=torch.bool); m[:3, :3] = False
        feats[m] = torch.rand(int(m.sum()), feats.shape[-1], generator=g)
        sf.append(replace(f, cells=tuple(cells), links=replace(f.links, features=feats)))
    frames = tuple(sf)
    prices = prices.clone(); prices[3:] = torch.rand(prices[3:].shape, generator=g, dtype=prices.dtype)
frames3 = tuple(SL.local_frame(f) for f in frames)
L, _ = fresh_learner()
L.prepare_collection()

# counters: encoder calls per critic row (both native and compact paths go through REncoderE64.forward)
CALLS = dict(n=0)
_enc = RA.REncoderE64.forward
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
res = dict(label='site-local learner benchmark (isolated three-cell world records)' if fx['world_active_cells'] == 3 else 'site-local learner benchmark (records from the 21-cell world: all 7 sites transmitting)',
           arch=a.arch, arm=a.arm, scramble=a.scramble, checkpoint=str(CK), fixture=str(FX), world_active_cells=fx['world_active_cells'],
           records=sum(len(r.actors) for r in site_tr.records), slots=len(site_tr.records), env={k: v for k, v in os.environ.items() if k.startswith('ORAN_')})
torch.cuda.reset_peak_memory_stats()
if a.arm == 'padded':
    for n, l in (('freeze_prefix_batch', 'critic_freeze'), ('prefix_ppo_epochs', 'actor_ppo'), ('fit_prefix_values', 'critic_fit')):
        timed(RL, n, l)
    from oran_scheduler.rl.portfolio.rwt.collection import CohortData
    data = replace(type('D', (), {})(), ) if False else None
    class D: pass
    data = D(); data.trajectory = site_tr; data.frames = frames; data.require_actor = lambda: None
    CALLS['n'] = 0; torch.cuda.synchronize(); t0 = time.perf_counter()
    upd = L.actor_update(data, prices)
    torch.cuda.synchronize(); res['update_s'] = time.perf_counter() - t0
    res['critic_rows'] = len(upd.get('critic') or [])
elif a.arm == 'local':
    torch.cuda.synchronize(); t0 = time.perf_counter()
    reference = copy.deepcopy(L.actor).eval().requires_grad_(False)
    CALLS['n'] = 0; t = time.perf_counter(); batch = SL.freeze_local(site_tr, frames3, L.critic, prices[list(SITE)], trace_lambda=cfg['gae_lambda']); torch.cuda.synchronize(); T['critic_freeze'] = time.perf_counter() - t
    res['freeze_encoder_calls'] = CALLS['n']
    t = time.perf_counter(); actor = PT.prefix_ppo_epochs(L.actor, reference, L.optimizers['actor'], batch, epochs=cfg['epochs'],
                                                           entropy_coefficient=.001 * max(0., 1 - L.world_ttis / 200000)); torch.cuda.synchronize(); T['actor_ppo'] = time.perf_counter() - t
    CALLS['n'] = 0; t = time.perf_counter(); critic = SL.fit_local(L.critic, L.optimizers['critic'], batch, epochs=cfg['epochs']); torch.cuda.synchronize(); T['critic_fit'] = time.perf_counter() - t
    res['fit_encoder_calls'] = CALLS['n']
    L.version += 1; L.world_ttis += len(frames3)
    res['update_s'] = time.perf_counter() - t0
    upd = dict(actor=actor, critic=critic)
    res['critic_rows'] = len(critic); res['fit_rows_per_epoch'] = critic[0]['rows'] if critic else None
    res['advantage_scale'] = batch.advantage_scale; res['examples'] = len(batch.examples)
elif a.arm == 'isolate':
    batch = SL.freeze_local(site_tr, frames3, L.critic, prices[list(SITE)], trace_lambda=cfg['gae_lambda'])    # identical local targets
    state = copy.deepcopy(L.critic.state_dict()); ostate = copy.deepcopy(L.optimizers['critic'].state_dict())
    def padded_forward(t, prefix):
        pred = L.critic(frames[t].to(dev), prefix.to(dev))[list(SITE)]                                         # 21-cell computation
        return pred, frames3[t].to(dev)
    out = {}
    for name, fw in (('padded_forward', padded_forward), ('compact_forward', None)):
        L.critic.load_state_dict(state); L.optimizers['critic'].load_state_dict(copy.deepcopy(ostate))
        CALLS['n'] = 0; torch.cuda.synchronize(); t = time.perf_counter()
        rep = SL.fit_local(L.critic, L.optimizers['critic'], batch, epochs=cfg['epochs'], forward=fw)
        torch.cuda.synchronize(); out[name] = dict(fit_s=time.perf_counter() - t, encoder_calls=CALLS['n'], rows=rep[0]['rows'], epochs=len(rep),
                                                   losses=[r['loss'] for r in rep], peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20)
        torch.cuda.reset_peak_memory_stats()
    res['isolation'] = out; upd = {}
if a.arm in ('padded', 'local'):
    res['stages'] = dict(T); res['peak_gpu_MiB'] = torch.cuda.max_memory_allocated() / 2**20
    res['encoder_calls_total'] = CALLS['n'] if a.arm == 'padded' else None
    rows = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
    res['actor_steps'] = [dict(accepted=r.get('accepted'), reason=r.get('reason')) for r in rows]
    res['actor_sha256'] = sha(L.actor.state_dict()); res['critic_sha256'] = sha(L.critic.state_dict())
    res['critic_opt_steps'] = [int(s['step']) for s in L.optimizers['critic'].state_dict()['state'].values()][:1]
res['local_counters'] = dict(critic_rows=SL.COUNTERS['critic_rows'], cells_per_row=sorted(SL.COUNTERS['cells_per_row']), encoder_calls=SL.COUNTERS['encoder_calls'])
if a.out: Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != 'env'}, default=str))
