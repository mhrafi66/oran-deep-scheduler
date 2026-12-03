#!/usr/bin/env python3
"""Stage 7: W padded (native 21-cell full-pool critic + 21-cell world-mean V-MPO advantage) vs site-local update
(RWT teacher-optimized tree, reference implementation; long-run W checkpoint loaded strictly).
Local W:
* critic: the same unconditioned full-pool critic weights applied to the 3 local cells (site_local.value, prefix=None);
* V-MPO advantage per world TTI: native = network_lagrangian over ALL 21 cells of the physical GAE (mean over 21);
  local = component GAE on the site's own 3 feedback rows, network_lagrangian over the 3 cells (mean over 3) with the
  site's 3 dual rows; same decision-TTI rule (TTIs with a genuine site decision);
* V-MPO step, eta/alpha duals, top-half elites, exact masked-KL checks and rollback unchanged; the trust budget
  epsilon_kl = 0.02 x (controlled cells): native 0.02 x 21, local 0.02 x 3 (documented normalization);
* critic fit: 4 epochs over the 16 frames, local masked loss over the 3 cells.
Arms: --collect, --arm padded|local|isolate, --scramble (as prefix_local_bench.py)."""
import argparse, copy, copyreg, hashlib, json, os, sys, time, types
from dataclasses import replace, asdict
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--fixture', required=True); ap.add_argument('--out', default=None)
ap.add_argument('--collect', action='store_true'); ap.add_argument('--arm', default=None, choices=['padded', 'local', 'isolate']); ap.add_argument('--scramble', action='store_true')
a = ap.parse_args()
H = Path.home(); TREE = H / 'ORAN_RWT_Teacher_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.rwt import learner as RL, runtime as RT
from oran_scheduler.rl.portfolio.rwt.collection import collect
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.numerical_targets import physical_component_gae
from oran_scheduler.rl.portfolio.learning_core import network_lagrangian, w_vmpo_objectives
from oran_scheduler.rl.portfolio.w_physical_vmpo import WPhysicalActorBatch
from oran_scheduler.rl.portfolio.w_adaptive_vmpo import w_adaptive_vmpo_step
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
from oran_scheduler.rl import phase6_r_actor as RA
import site_local as SL
SITE = SL.SITE; dev = 'cuda:0'
cfg = json.loads((TREE / 'configs/rwt/fullscale/w_15cells_40ue_18prb_512cohorts.json').read_text()); cfg['temporal']['active_cells'] = 3
CK = H / 'oran-rwt-long-15cells-20261119T211737Z/w/segment-1/cohort_012.pt'
sha = lambda sd: hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in sd.values())).hexdigest()


def fresh():
    bootstrap(cfg['seed'], 'W'); L = RL.RWTLearner('W', RT.make_actor('W', dev), cfg)
    raw = torch.load(CK, map_location='cpu', weights_only=True); d = unpack(raw) if 'learner' not in raw else raw
    L.load_state_dict(d['learner']); restore_rng(d['rng']); return L, d['prices']


FX = Path(a.fixture)
if a.collect:
    L, prices = fresh(); L.prepare_collection(); torch.cuda.synchronize(); t = time.perf_counter()
    d = collect('W', L.actor, TemporalProtocol(**cfg['temporal']), seed=RT.seed_for(cfg, 'actor', 999), layout_seed=cfg['seed'], prices=prices, device=dev)
    torch.cuda.synchronize(); el = time.perf_counter() - t
    torch.save(dict(trajectory=d.trajectory, frames=d.frames, prices=prices, world_active_cells=3, collection_s=el), FX)
    print(json.dumps(dict(collected=str(FX), collection_sionna_s=el, records=sum(len(r.actors) for r in d.trajectory.records)))); sys.exit(0)
fx = torch.load(FX, map_location='cpu', weights_only=False)
tr, frames, prices = fx['trajectory'], fx['frames'], fx['prices']
site_tr = replace(tr, records=tuple(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}) for r in tr.records))
if a.scramble:
    g = torch.Generator().manual_seed(4321)
    site_tr = replace(site_tr, records=tuple(replace(r, feedback=torch.cat((r.feedback[:3], torch.rand(r.feedback[3:].shape, generator=g, dtype=r.feedback.dtype) * 10))) for r in site_tr.records))
    sf = []
    for f in frames:
        cells = list(f.cells)
        for c in range(3, 21): cells[c] = replace(cells[c], ue=torch.rand(cells[c].ue.shape, generator=g))
        feats = f.links.features.clone(); m = torch.ones(21, 21, dtype=torch.bool); m[:3, :3] = False
        feats[m] = torch.rand(int(m.sum()), feats.shape[-1], generator=g); sf.append(replace(f, cells=tuple(cells), links=replace(f.links, features=feats)))
    frames = tuple(sf); prices = prices.clone(); prices[3:] = torch.rand(prices[3:].shape, generator=g, dtype=prices.dtype)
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
res = dict(label='site-local learner benchmark (isolated three-cell world records)', arch='W', arm=a.arm, scramble=a.scramble, checkpoint=str(CK),
           records=sum(len(r.actors) for r in site_tr.records), slots=len(site_tr.records))
torch.cuda.reset_peak_memory_stats()


def local_values():
    with torch.no_grad():
        return torch.stack([SL.value(L.critic, f.to(dev), None).cpu().double() for f in frames3])


def local_batch(values):
    feedback = torch.stack([r.feedback[list(SITE)].double() for r in site_tr.records])
    tl = torch.cat((values, torch.zeros(1, 3, 44, dtype=torch.float64)))
    adv, tg = physical_component_gae(feedback.numpy(), tl.numpy(), trace_lambda=cfg['gae_lambda'], terminal=True)
    adv = torch.from_numpy(adv); lam = prices[list(SITE)].double()
    world = network_lagrangian(adv[:, :, 0], adv[:, :, 1:], lam)                    # mean over the 3 site cells
    dec = tuple(r.tti_index for r in site_tr.records if any(bool(s.genuine.any()) for s in r.actors.values()))
    b = WPhysicalActorBatch(trajectory=site_tr, decision_ttis=dec, scalar_advantages=world[list(dec)].clone(), duals=lam, dual_version=None,
                            physical_ttis=len(site_tr.records), baseline='frozen-predecision-44-component-values (site-local, 3 cells)', timely_reward=float(feedback[:, :, 0].sum()))
    return b, torch.from_numpy(tg)


if a.arm == 'padded':
    for n, l in (('w_adaptive_vmpo_step', 'actor_vmpo'), ('make_w_physical_actor_batch', 'advantage_batch')): timed(RL, n, l)
    timed(RL.RWTLearner, 'fit_w_values', 'critic_fit')
    class D: pass
    data = D(); data.trajectory = site_tr; data.frames = frames; data.require_actor = lambda: None
    torch.cuda.synchronize(); t0 = time.perf_counter(); upd = L.actor_update(data, prices); torch.cuda.synchronize()
    res['update_s'] = time.perf_counter() - t0; res['encoder_calls_total'] = CALLS['n']; res['epsilon_kl'] = L.prices.epsilon_kl
elif a.arm == 'local':
    L.prices.epsilon_kl = .02 * 3                                                       # per-cell trust budget x 3 controlled cells
    torch.cuda.synchronize(); t0 = time.perf_counter(); reference = copy.deepcopy(L.actor).eval().requires_grad_(False)
    CALLS['n'] = 0; t = time.perf_counter(); vals = local_values(); batch, targets = local_batch(vals); torch.cuda.synchronize(); T['critic_values_and_advantage'] = time.perf_counter() - t; res['value_encoder_calls'] = CALLS['n']
    actor = []; t = time.perf_counter()
    for _ in range(cfg['epochs']):
        step = w_adaptive_vmpo_step(actor=L.actor, reference=reference, actor_optimizer=L.optimizers['actor'], prices=L.prices,
                                    eta_optimizer=L.optimizers['eta'], alpha_optimizer=L.optimizers['alpha'], batch=batch)
        actor.append(dict(accepted=step.accepted))
        if not step.accepted: break
    torch.cuda.synchronize(); T['actor_vmpo'] = time.perf_counter() - t
    CALLS['n'] = 0; t = time.perf_counter(); opt = L.optimizers['critic']; crows = []
    for _ in range(cfg['epochs']):
        opt.zero_grad(set_to_none=True); total = 0.
        for f, y in zip(frames3, targets):
            fr = f.to(dev); pred = SL.value(L.critic, fr, None)
            l = SL.loss(pred * 1024., y.to(pred) * 1024., fr) / len(frames3)
            l.backward(); total += float(l.detach())
        norm = torch.nn.utils.clip_grad_norm_(L.critic.parameters(), 1., error_if_nonfinite=True); opt.step(); crows.append(dict(loss=total, gradient_norm=float(norm)))
    torch.cuda.synchronize(); T['critic_fit'] = time.perf_counter() - t; res['fit_encoder_calls'] = CALLS['n']
    L.version += 1; L.world_ttis += len(frames3); res['update_s'] = time.perf_counter() - t0; res['epsilon_kl'] = L.prices.epsilon_kl
    upd = dict(actor=actor, critic=crows); res['decision_ttis'] = len(batch.decision_ttis)
elif a.arm == 'isolate':
    vals = local_values(); _, targets = local_batch(vals)
    st = copy.deepcopy(L.critic.state_dict()); ost = copy.deepcopy(L.optimizers['critic'].state_dict()); out = {}
    for name in ('padded_forward', 'compact_forward'):
        L.critic.load_state_dict(st); L.optimizers['critic'].load_state_dict(copy.deepcopy(ost)); opt = L.optimizers['critic']; CALLS['n'] = 0
        torch.cuda.synchronize(); t = time.perf_counter(); losses = []
        for _ in range(cfg['epochs']):
            opt.zero_grad(set_to_none=True); total = 0.
            for f21, f3, y in zip(frames, frames3, targets):
                fr3 = f3.to(dev)
                pred = L.critic(f21.to(dev))[list(SITE)] if name == 'padded_forward' else SL.value(L.critic, fr3, None)
                l = SL.loss(pred * 1024., y.to(pred) * 1024., fr3) / len(frames3); l.backward(); total += float(l.detach())
            torch.nn.utils.clip_grad_norm_(L.critic.parameters(), 1.); opt.step(); losses.append(total)
        torch.cuda.synchronize(); out[name] = dict(fit_s=time.perf_counter() - t, encoder_calls=CALLS['n'], frames=len(frames3), epochs=cfg['epochs'], losses=losses)
    res['isolation'] = out; upd = {}
if a.arm in ('padded', 'local'):
    res['stages'] = dict(T); res['peak_gpu_MiB'] = torch.cuda.max_memory_allocated() / 2**20
    res['actor_steps'] = [dict(accepted=r.get('accepted')) for r in (upd.get('actor') or [])]; res['critic_rows'] = len(upd.get('critic') or [])
    res['actor_sha256'] = sha(L.actor.state_dict()); res['critic_sha256'] = sha(L.critic.state_dict())
res['local_counters'] = dict(critic_rows=SL.COUNTERS['critic_rows'], cells_per_row=sorted(SL.COUNTERS['cells_per_row']))
if a.out: Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, default=str))
