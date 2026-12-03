#!/usr/bin/env python3
"""FULL SITE SCHEDULING timer (Stage 3f revision, boundary 2): host observation arrival -> third usable grant on host.

Explicit re-implementation of act_portfolio_world's non-T path, stage by stage, with an exchangeable actor:
  transfer_in : local cell state + published report (+ X reported rates) host -> device
  prep        : state.require_training_ready, shortlist_with_required_retries, from_phase4 (+ X public aux)
  actor       : complete discrete decision (reference actor, or the exact optimized eager / CUDA-graph runner)
  legality    : bridge_portfolio_action minus grant construction (trace/identity checks, HARQ retry merge, legality)
  grant       : freeze_transmitter_from_report (MU-MIMO precoders / layers / MCS = the grant), timed by a wrapper
  output      : allocation + frozen transmit plan copied to host (the usable grant)
PRIMARY run (default): no stage synchronisation; the slot total ends when the third cell's grant is on the host
(the final device->host copy synchronises). ATTRIBUTION run (--attribute): torch.cuda.synchronize() between stages
-- used only for the breakdown, never for the total. Service time only (inputs present at slot start, back-to-back,
no queue); queueing appears in the concurrent run.
Decisions are checked: physical decision == recorded behaviour decision (sampled reference) and decision digest per cell
(compare greedy reference vs optimized across runs).
"""
import argparse, copyreg, hashlib, importlib.util, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser()
ap.add_argument('--arch', required=True, choices=['X', 'R'])
ap.add_argument('--actor', default='reference', choices=['reference', 'fast', 'graph'])
ap.add_argument('--mode', default='greedy', choices=['greedy', 'sampled'])
ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--reps', type=int, default=4); ap.add_argument('--attribute', action='store_true')
ap.add_argument('--share-report', action='store_true', help='one device copy of the published report per slot (exact)')
ap.add_argument('--site-report', action='store_true', help='Stage 4a: only the site UE rows (0..119), pinned non_blocking, once per slot')
ap.add_argument('--fast-freeze', action='store_true', help='Stage 4a: freeze_fast (bitwise-equal opt-in)')
ap.add_argument('--save-plans', default=None)
ap.add_argument('--nosync', action='store_true', help='Stage 4a: freeze_fast with sync-free exact RZF/SINR ports')
a = ap.parse_args()
H = Path.home()
TREE = H / ('ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated' if a.arch == 'X' else 'ORAN_RWT_Teacher_Optimization')
FAST = {'X': H / 'ORAN_X_Inference_Optimization/src/oran_scheduler/rl/portfolio/x_fast.py',
        'R': H / 'ORAN_R_Inference_Optimization/src/oran_scheduler/rl/phase6_r_fast.py'}[a.arch]
CKPT = {'X': H / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/cand_b0/checkpoint.pt',
        'R': H / 'oran-rwt-long-15cells-20261119T211737Z/r/segment-0/cohort_001.pt'}[a.arch]
for p in (TREE / 'scripts', TREE / 'src', TREE):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_grant as FG
import oran_scheduler
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio import physical_bridge as PB
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.simulator import phase6_r_phy_bridge as RB
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.utils.physical_rng import policy_generator
dev = torch.device('cuda:0')

raw = torch.load(CKPT, map_location='cpu', weights_only=False)
if 'learner' not in raw:
    from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
    raw = unpack(raw)
sd = raw['learner']['modules']['actor']
runner = None
if a.actor == 'reference':
    if a.arch == 'X':
        from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor as Cls
    else:
        from oran_scheduler.rl.phase6_r_actor import RRelationalActor as Cls
else:
    if a.mode != 'greedy':
        sys.exit('optimized runners are greedy-only')
    # the optimized module's dependencies (x_actor, x_bundles, phase6_r_actor, common) are byte-identical in both trees
    pkg = 'oran_scheduler.rl.portfolio' if a.arch == 'X' else 'oran_scheduler.rl'
    spec = importlib.util.spec_from_file_location(pkg + '.' + FAST.stem, FAST)
    mod = importlib.util.module_from_spec(spec); mod.__package__ = pkg; sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    Cls = mod.XCompletionBundleActorFast if a.arch == 'X' else mod.RRelationalActorFast
actor = Cls().to(dev); actor.load_state_dict(sd, strict=False); actor.eval()
if a.actor == 'graph':
    runner = (mod.XCudaGraphGreedy if a.arch == 'X' else mod.RCudaGraphGreedy)(actor)
if a.arch == 'X':
    from oran_scheduler.rl.portfolio.x_actor import x_public_aux_from_state

FX = Path(a.fixture)
meta = json.loads((FX / 'capture_meta.json').read_text())
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
seeds = {k: c['cohort_seed'] for k, c in enumerate(meta['cohorts'])}
slots = {}
for r in inputs:
    slots.setdefault((r['cohort'], r['tti']), []).append(r)
slots = [sorted(slots[k], key=lambda z: z['cell']) for k in sorted(slots)]

T = {}
SYNC = a.attribute
FG.NOSYNC = a.nosync
_freeze = FG.freeze_fast if a.fast_freeze else RB.freeze_transmitter_from_report
def timed_freeze(*x, **k):
    if SYNC: torch.cuda.synchronize()
    t = time.perf_counter()
    try:
        return _freeze(*x, **k)
    finally:
        if SYNC: torch.cuda.synchronize()
        T['grant'] = T.get('grant', 0.) + time.perf_counter() - t
RB.freeze_transmitter_from_report = timed_freeze


def mark(name, t0):
    if SYNC: torch.cuda.synchronize()
    t = time.perf_counter(); T[name] = T.get(name, 0.) + t - t0; return t


def cell(r, shared_report):
    kw = r['kwargs']; t = time.perf_counter()
    state = _tree_copy(kw['state'], dev)
    report = shared_report if shared_report is not None else _tree_copy(kw['reported_csi'], dev)
    rates = kw['x_rates'].to(dev) if (a.arch == 'X' and kw.get('x_rates') is not None) else None
    t = mark('transfer_in', t)
    state.require_training_ready()
    ids = shortlist_with_required_retries(state, tuple(int(u) for u in kw['shortlist']))
    obs = from_phase4(state.tensors, ids).to(dev)
    aux = x_public_aux_from_state(state=state, obs=obs, reported_rates=rates, rate_source=kw['x_rate_source'],
                                  data_re_per_rbg=kw['x_data_re_per_rbg']) if a.arch == 'X' else None
    t = mark('prep', t)
    if runner is not None:
        trace = runner(obs, aux) if a.arch == 'X' else runner(obs)
    else:
        g = policy_generator(seeds[r['cohort']], a.arch, r['cell'], r['tti'], dev)
        trace = (actor(obs, aux, greedy=a.mode == 'greedy', generator=g) if a.arch == 'X'
                 else actor(obs, greedy=a.mode == 'greedy', generator=g))
    t = mark('actor', t)
    g0 = T.get('grant', 0.)
    phys = PB.bridge_portfolio_action(architecture=a.arch, state=state, observation=obs, trace=trace, reported_csi=report,
                                      local_to_global=kw['local_to_global'], serving_cell_index=kw['serving_cell_index'],
                                      tx_power_w=kw['tx_power_w'], noise_power_w=kw['noise_power_w'],
                                      subcarriers_per_rbg=kw['subcarriers_per_rbg'], rbg_subcarrier_spans=kw['rbg_subcarrier_spans'])
    t2 = mark('bridge_total', t); T['legality'] = T.get('legality', 0.) + (t2 - t) - (T.get('grant', 0.) - g0); t = t2
    alloc = phys.physical.decision.allocation.candidate_by_user_slot.cpu()
    plan = _tree_copy(phys.physical.transmission, 'cpu')
    mark('output', t)
    cell.last_plan = plan
    return alloc


res = dict(nosync=a.nosync, site_report=a.site_report, fast_freeze=a.fast_freeze, arch=a.arch, actor=a.actor, mode=a.mode, attribute=a.attribute, share_report=a.share_report, tree=str(TREE),
           import_path=oran_scheduler.__file__, actor_class=f'{Cls.__module__}.{Cls.__name__}',
           actor_source=(str(FAST) if a.actor != 'reference' else sys.modules[Cls.__module__].__file__), runner=type(runner).__name__ if runner else None,
           checkpoint=str(CKPT), gpu=torch.cuda.get_device_name(0), unique_slots=len(slots), reps=a.reps,
           slot_ms=[], per_cell_ms=[], stage_ms_per_slot=[], decisions_match_recorded=[], digests=[])
PIN = {}; PLANS = []
REPLAYS = [0]; _rep = torch.cuda.CUDAGraph.replay
def crep(self):
    REPLAYS[0] += 1; return _rep(self)
torch.cuda.CUDAGraph.replay = crep
fb0 = getattr(actor, 'fallbacks', None)
with torch.inference_mode() if a.actor != 'reference' else torch.no_grad():
    for rep in range(a.reps + 1):                        # rep 0 = warm-up (untimed in the summary)
        for slot in slots:
            torch.cuda.synchronize(); T.clear(); ts = time.perf_counter()
            shared = (FG.site_report(slot[0]['kwargs']['reported_csi'], slice(0, 120), dev, pinned_cache=PIN) if a.site_report
                      else _tree_copy(slot[0]['kwargs']['reported_csi'], dev) if a.share_report else None)
            if shared is not None:
                T['transfer_in'] = time.perf_counter() - ts
            per = []
            for r in slot:
                tc = time.perf_counter(); alloc = cell(r, shared); per.append(1e3 * (time.perf_counter() - tc))
                if rep == 0:
                    res['decisions_match_recorded'].append(bool(torch.equal(alloc, r['decision'].allocation.candidate_by_user_slot.cpu())))
                    res['digests'].append(hashlib.sha256(alloc.numpy().tobytes()).hexdigest()[:16]); PLANS.append(cell.last_plan)
            total = 1e3 * (time.perf_counter() - ts)
            if rep > 0:
                res['slot_ms'].append(total); res['per_cell_ms'] += per
                res['stage_ms_per_slot'].append({k: 1e3 * v for k, v in T.items()})
torch.cuda.CUDAGraph.replay = _rep
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
stages = sorted({k for d in res['stage_ms_per_slot'] for k in d})
res['summary'] = dict(slot_ms=dict(n=len(res['slot_ms']), p50=q(res['slot_ms'], .5), p95=q(res['slot_ms'], .95), p99=q(res['slot_ms'], .99), max=max(res['slot_ms'])),
                      per_cell_ms_p50=q(res['per_cell_ms'], .5),
                      stage_ms_p50={k: q([d.get(k, 0.) for d in res['stage_ms_per_slot']], .5) for k in stages},
                      stage_ms_mean={k: sum(d.get(k, 0.) for d in res['stage_ms_per_slot']) / len(res['stage_ms_per_slot']) for k in stages},
                      decisions_match_recorded=sum(res['decisions_match_recorded']), decisions=len(res['decisions_match_recorded']),
                      graph_replays=REPLAYS[0], fallbacks=(actor.fallbacks - fb0) if fb0 is not None else None,
                      peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
                      fits_0p5ms=q(res['slot_ms'], .99) <= 0.5, fits_0p1ms=q(res['slot_ms'], .99) <= 0.1)
Path(a.out).write_text(json.dumps(res, indent=1))
if a.save_plans: torch.save(PLANS, a.save_plans)
res['summary']['miss_0p5ms'] = sum(1 for x in res['slot_ms'] if x > 0.5); res['summary']['miss_0p1ms'] = sum(1 for x in res['slot_ms'] if x > 0.1)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(dict(site=a.site_report, fast=a.fast_freeze, arch=a.arch, actor=a.actor, mode=a.mode, attribute=a.attribute, share=a.share_report, **{k: v for k, v in res['summary'].items() if k != 'stage_ms_p50'}),
                 default=lambda x: round(x, 3)))
