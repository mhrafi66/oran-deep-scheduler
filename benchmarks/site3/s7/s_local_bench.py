#!/usr/bin/env python3
"""Stage 7S: S native per-cohort learner stages (fit_teacher -> update_world -> fit_prefix) on a CLEAN three-cell
history (site_bench/s7/s_gen.py fixture), padded (native 21-cell objects) vs genuinely site-local (3-cell objects).
SIMULATOR-ASSISTED: the world-Q contrast fit and the prefix learner consume matched ADD/STOP branch labels.

--arm local  : opt-in in-process patches (frozen S tree untouched), eager reference (fast paths assume 21 cells):
   * replay records: frame -> 3-cell LocalFrame (site cells + 3x3 intra-site links), allocation [3,18,40], feedback [3,44],
     shortlists/reserved retries of site cells only; prefix-contrast rows: delta_components [3,44], contrast frame 3-cell,
     ADD/STOP incidences [3,18,40]; prices [3,43]
   * JointAllocationQ.forward / relabel_frame / allocation_from_traces generalised to N = 3 (same weights, same operations)
   * scalarisation: mean over the 3 site cells (scalar_reward and the contrast label are already means over their rows);
     return scale = N x 1e6 / (8 x packet bytes): 21 -> 3 (keeps the network-sum interpretation of mean x scale)
   * world-MPO trust checks: accept kl <= 2 x 0.02 x N, dual target 0.02 x N: 21 -> 3 (per-cell budget x controlled cells)
--arm padded : the unmodified native learner on the same fixture (21-cell objects), env as given (graph + reuse validated).
--scramble   : (local) outside-site private fields replaced by random values before conversion; local records/labels fixed.
"""
import argparse, copy, copyreg, hashlib, inspect, json, os, sys, textwrap, time, types
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--arm', required=True, choices=['local', 'padded']); ap.add_argument('--scramble', action='store_true'); a = ap.parse_args()
H = Path.home(); TREE = H / 'ORAN_S_Training_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from oran_scheduler.rl.portfolio.s_d3.learner import D3PhysicalLearner
from oran_scheduler.rl.portfolio.s_d3 import learner as SLRN, mpo as SMPO, world_targets as SWT, world_critic as SWC
from oran_scheduler.rl.portfolio import network_models as NM, s_training as ST
from oran_scheduler.rl.portfolio.s_learnability.contract import configure
from oran_scheduler.utils.physical_rng import restore_rng
from oran_scheduler.rl import phase6_r_actor as RA
import site_local as SLC
SITE = SLC.SITE; N = len(SITE); dev = 'cuda:0'
fx = torch.load(a.fixture, map_location='cpu', weights_only=False)
cfg = fx['cfg']; configure(dev, cfg['seed'], require_slurm=False)
L = D3PhysicalLearner(cfg, dev); L.load_state_dict(fx['learner']); restore_rng(fx['rng'])
prices = fx['prices'].clone(); d1rec = fx['d1rec']; demos = fx['demos']
sha = lambda sd: hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in sd.values())).hexdigest()
episodes = L.replay.episodes if hasattr(L.replay, 'episodes') else None
counts = dict(replay_episodes=len(episodes), replay_transitions=len(L.replay), fresh_site_slots=sum(len(e) for e in episodes if e[0]['cohort'] == 5),
              historical_transitions=sum(len(e) for e in episodes if e[0]['cohort'] != 5), contrast_rows=len(L.prefix_replay), demos=len(demos) if demos else 0)

if a.scramble:                                         # outside-site private fields: random; site rows / labels untouched
    g = torch.Generator().manual_seed(4321)
    def scr_frame(f):
        cells = list(f.cells)
        for c in range(N, 21): cells[c] = replace(cells[c], ue=torch.rand(cells[c].ue.shape, generator=g))
        feats = f.links.features.clone(); m = torch.ones(21, 21, dtype=torch.bool); m[:N, :N] = False
        feats[m] = torch.rand(int(m.sum()), feats.shape[-1], generator=g)
        return replace(f, cells=tuple(cells), links=replace(f.links, features=feats))
    for e in episodes:
        for r in e:
            r['frame'] = scr_frame(r['frame']); r['feedback'] = r['feedback'].clone(); r['feedback'][N:] = torch.rand(r['feedback'][N:].shape, generator=g, dtype=torch.float64)
            al = r['allocation'].clone(); al[N:] = torch.rand(al[N:].shape, generator=g) > .5; r['allocation'] = al
    for r in L.prefix_replay:
        r['delta_components'] = r['delta_components'].clone(); r['delta_components'][N:] = torch.rand(r['delta_components'][N:].shape, generator=g, dtype=torch.float64)
        c = r['contrast']; c['frame'] = scr_frame(c['frame'])
        for k in ('stop_incidence', 'add_incidence'):
            x = c[k].clone(); x[N:] = torch.rand(x[N:].shape, generator=g) > .5; c[k] = x
    prices[N:] = torch.rand(prices[N:].shape, generator=g, dtype=prices.dtype)

SHAPES = dict(q_allocation=set(), q_cells=set(), relabel_cells=set())
if a.arm == 'local':
    # ---- data: three-cell views
    for e in episodes:
        for r in e:
            r['frame'] = SLC.local_frame(r['frame']); r['allocation'] = r['allocation'][:N].clone(); r['feedback'] = r['feedback'][:N].clone()
            r['shortlists'] = {c: v for c, v in r['shortlists'].items() if c < N}; r['reserved'] = tuple(x for x in r['reserved'] if x[0] < N)
            for k in ('native_actions', 'legal_masks', 'legal_mask_sha256'):
                if isinstance(r.get(k), dict): r[k] = {c: v for c, v in r[k].items() if c < N}
    for r in L.prefix_replay:
        r['delta_components'] = r['delta_components'][:N].clone(); c = r['contrast']
        c['frame'] = SLC.local_frame(c['frame']); c['stop_incidence'] = c['stop_incidence'][:N].clone(); c['add_incidence'] = c['add_incidence'][:N].clone()
        c['reserved'] = tuple(x for x in c['reserved'] if x[0] < N)
    prices = prices[:N].clone()
    # ---- code: N-cell generalisations (same parameters / operations)
    def relabel_frame(frame, duals):
        if duals.shape != (len(frame.cells), 43) or not torch.isfinite(duals).all() or (duals < 0).any():
            raise ValueError('Current duals must be finite Nx43')
        SHAPES['relabel_cells'].add(len(frame.cells)); cells = []
        for cid, full in enumerate(frame.cells):
            ue = full.ue.clone(); glob = full.global_features.clone(); lam = duals[cid].to(ue)
            ue[:, 15] = lam[:40] / (1 + lam[:40]); glob[8:11] = lam[40:] / (1 + lam[40:]); cells.append(replace(full, ue=ue, global_features=glob))
        return replace(frame, cells=tuple(cells))
    def allocation_from_traces(traces, device):
        incidence = torch.zeros(N, 18, 40, dtype=torch.bool, device=device)
        for cid, trace in traces.items():
            ids = trace.decision.queue_ue_by_candidate
            for m in range(18):
                for pos in trace.allocation.candidate_by_user_slot[:, m].tolist():
                    if pos >= 0: incidence[cid, m, ids[pos]] = True
        return incidence
    def q_forward(self, frame, allocation, duals):
        frame = relabel_frame(frame, duals); n = len(frame.cells)
        if allocation.shape != (n, 18, 40) or allocation.dtype != torch.bool: raise ValueError('Complete joint incidence required')
        SHAPES['q_allocation'].add(tuple(allocation.shape)); SHAPES['q_cells'].add(n)
        z = lambda *s, dt=torch.bool: torch.zeros(*s, dtype=dt, device=allocation.device)
        prefix = NM.ConstructionPrefix(allocation, z(n, 18), z(n, 40), z(n, 40), z(n, 40, dt=torch.float32), z(n, 4, dt=torch.float32))
        _, context, global_token = SLC.representation(self.representation, frame, prefix)
        multiplier = []; summary = []
        for cid, full in enumerate(frame.cells):
            lam = duals[cid].to(context); tme = full.global_features[6]
            features = torch.stack((lam[:40] / (1 + lam[:40]), tme.expand(40)), -1); valid = full.ue_valid
            emb = (self.lambda_time(features) * valid[:, None]).sum(0) / valid.sum().clamp_min(1)
            multiplier.append(emb + self.class_time(torch.cat((lam[40:] / (1 + lam[40:]), tme[None]))))
            inc = allocation[cid].to(context.dtype); rank = torch.where(full.ue[:, 12] >= .5, 1., (full.ue[:, 10] * 2).round().clamp(1, 2))
            summary.append(torch.stack((full.eligible.float().mean(), full.rbg[:, 2].mean(), inc.sum(1).mean() / 8, (inc * rank[None]).sum() / (18 * 16),
                                        inc.any(1).float().mean(), inc.sum(0).mean() / 18)))
        return self.head(torch.cat((context.mean(0) + global_token, torch.stack(multiplier).mean(0), self.summary(torch.stack(summary)).mean(0)))).squeeze(-1)
    NM.relabel_frame = relabel_frame; ST.relabel_frame = relabel_frame
    for mod in (ST, SMPO, SWT): mod.allocation_from_traces = allocation_from_traces
    NM.JointAllocationQ.forward = q_forward
    src = textwrap.dedent(inspect.getsource(SMPO.D3MPO.improve_actor)).replace('.02 * 21', '.02 * _SITE_N')
    ns = dict(SMPO.__dict__); ns['_SITE_N'] = N; exec(compile(src, SMPO.__file__, 'exec'), ns); SMPO.D3MPO.improve_actor = ns['improve_actor']
    L.scale = N * 1e6 / (8 * cfg['temporal']['packet_bytes']); L.mpo.return_scale = L.scale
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
timed(SLRN, 'fitted_retrace_evaluation', 'world_q_retrace_sweep_and_contrast_fit')
timed(SMPO.D3MPO, 'improve_actor', 'world_mpo_actor_improvement')
res = dict(label='SIMULATOR-ASSISTED (matched ADD/STOP branch labels) site-local S benchmark, isolated three-cell world records',
           arm=a.arm, scramble=a.scramble, env={k: v for k, v in os.environ.items() if k.startswith('ORAN_')}, counts=counts,
           fixture_log=fx['log'], return_scale=L.scale, cells=N if a.arm == 'local' else 21)
torch.cuda.reset_peak_memory_stats(); stages = {}
for name, fn in (('teacher_fit', lambda: L.fit_teacher(demos, d1rec)), ('world_update', lambda: L.update_world(prices, d1rec)), ('prefix_fit', lambda: L.fit_prefix(prices))):
    CALLS['n'] = 0; torch.cuda.synchronize(); t = time.perf_counter(); out = fn(); torch.cuda.synchronize()
    stages[name] = dict(seconds=time.perf_counter() - t, encoder_calls=CALLS['n']); res[name] = out
res['stages'] = stages; res['inner'] = dict(T); res['pure_learner_s'] = sum(v['seconds'] for v in stages.values())
res['peak_gpu_MiB'] = torch.cuda.max_memory_allocated() / 2**20
w = res['world_update']; rows = w.get('rows', [])
res['world_mpo'] = dict(updates=len(rows), attempted=[r.get('attempted_epochs') for r in rows], accepted=[r.get('accepted_epochs') for r in rows],
                        skips=[r.get('skip_reason') for r in rows])
cs = w.get('critic_sweep') or {}; res['retrace'] = {k: cs.get(k) for k in ('regression_steps', 'transitions', 'batch')}
res['shapes'] = {k: sorted(map(str, v)) for k, v in SHAPES.items()}
res['actor_sha256'] = sha(L.actor.state_dict()); res['q_sha256'] = sha(L.mpo.twins.state_dict()); res['prefix_sha256'] = sha(L.prefix.state_dict())
res['local_counters'] = dict(rows=SLC.COUNTERS['critic_rows'], cells_per_row=sorted(SLC.COUNTERS['cells_per_row']))
Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: res[k] for k in ('arm', 'scramble', 'counts', 'stages', 'inner', 'pure_learner_s', 'peak_gpu_MiB', 'world_mpo', 'retrace', 'shapes', 'actor_sha256', 'local_counters')}, default=str))
