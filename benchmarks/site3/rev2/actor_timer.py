#!/usr/bin/env python3
"""PURE ACTOR INFERENCE timer (Stage 3f revision, boundary 1).

Timed region: fully prepared DEVICE-RESIDENT local observation (+ X public aux) -> the actor's complete discrete scheduling
decision ready (trace incl. allocation). For X that is the whole XCompletionBundleActor decision: E64 encoder, up to 4
goal rounds (goal selection incl. STOP, bundle proposal + selection), the 8 residual rounds (ADD/STOP per band) and the
allocation. For R: encoder + 8 stages + STOP + allocation. Optimized runners include the single device->host read their
algorithm needs internally (proposal construction / allocation check) -- that read is part of producing the action.
EXCLUDED: Sionna, host observation preparation, H2D input transfer (inputs are pre-staged on the device), legality/HARQ
bridge, MU-MIMO transmitter freeze / grant construction, learner, queueing.

Per call: torch.cuda.synchronize(); CUDA event + perf_counter; call; event; synchronize -> wall_us and event_us
(event span covers the GPU stream from first to last enqueue; wall shows CPU-driven gaps as well).
Each implementation runs in its OWN process against its OWN source tree (both trees ship a package named oran_scheduler).
"""
import argparse, collections, hashlib, inspect, json, os, statistics, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--arch', required=True, choices=['X', 'R'])
ap.add_argument('--impl', required=True, choices=['reference', 'fast', 'graph'])
ap.add_argument('--mode', default='greedy', choices=['greedy', 'sampled'])
ap.add_argument('--obs', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--reps', type=int, default=30, help='timed trials per unique observation (per-cell timing)')
ap.add_argument('--slot-reps', type=int, default=20, help='timed trials per unique site slot (sequential 3-cell timing)')
ap.add_argument('--warmup', type=int, default=5)
a = ap.parse_args()
H = Path.home()
TREES = {('X', 'reference'): H / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated',
         ('X', 'fast'): H / 'ORAN_X_Inference_Optimization', ('X', 'graph'): H / 'ORAN_X_Inference_Optimization',
         ('R', 'reference'): H / 'ORAN_RWT_Teacher_Optimization',
         ('R', 'fast'): H / 'ORAN_R_Inference_Optimization', ('R', 'graph'): H / 'ORAN_R_Inference_Optimization'}
CKPT = {'X': H / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/cand_b0/checkpoint.pt',
        'R': H / 'oran-rwt-long-15cells-20261119T211737Z/r/segment-0/cohort_001.pt'}
TREE = TREES[(a.arch, a.impl)]
if a.mode == 'sampled' and a.impl != 'reference':
    sys.exit('optimized runners are greedy-only (deployment decoder); sampled = reference behaviour decoder')
for p in (TREE / 'scripts', TREE / 'src', TREE):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import oran_scheduler
from oran_scheduler.rl.phase6_r_actor import RObservation
dev = torch.device('cuda:0')
torch.backends.cudnn.benchmark = False

# ---------------------------------------------------------------- weights
raw = torch.load(CKPT[a.arch], map_location='cpu', weights_only=False)
if 'learner' not in raw:
    from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
    raw = unpack(raw)
sd = raw['learner']['modules']['actor']
if a.arch == 'X':
    from oran_scheduler.rl.portfolio.x_actor import XPublicAux
    if a.impl == 'reference':
        from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor as Cls
    else:
        from oran_scheduler.rl.portfolio.x_fast import XCompletionBundleActorFast as Cls
else:
    if a.impl == 'reference':
        from oran_scheduler.rl.phase6_r_actor import RRelationalActor as Cls
    else:
        from oran_scheduler.rl.phase6_r_fast import RRelationalActorFast as Cls
actor = Cls().to(dev)
missing = actor.load_state_dict(sd, strict=False)
actor.eval()
weights_sha = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in actor.state_dict().values())).hexdigest()

# ---------------------------------------------------------------- inputs (pre-staged on the device: excluded from timing)
rows = torch.load(a.obs, map_location='cpu', weights_only=False)
def build(r):
    o = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in r['obs'].items()}
    obs = RObservation(**o)
    aux = None
    if a.arch == 'X':
        aux = XPublicAux(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in r['aux'].items()})
    return obs, aux
staged = [build(r) for r in rows]
torch.cuda.synchronize()

gen_fn = None
if a.mode == 'sampled':
    from oran_scheduler.utils.physical_rng import policy_generator
    gen_fn = lambda r: policy_generator(r['cohort_seed'], a.arch, r['cell'], r['tti'], dev)

# ---------------------------------------------------------------- graph replay counter (class-level, counts every replay)
REPLAYS = collections.Counter()
_orig_replay = torch.cuda.CUDAGraph.replay
def _counting_replay(self):
    REPLAYS['replay'] += 1
    return _orig_replay(self)
torch.cuda.CUDAGraph.replay = _counting_replay

runner = None
if a.impl == 'graph':
    if a.arch == 'X':
        from oran_scheduler.rl.portfolio.x_fast import XCudaGraphGreedy as G
    else:
        from oran_scheduler.rl.phase6_r_fast import RCudaGraphGreedy as G
    t = time.perf_counter(); runner = G(actor); torch.cuda.synchronize(); capture_s = time.perf_counter() - t
else:
    capture_s = None


def call(i):
    obs, aux = staged[i]; r = rows[i]
    if runner is not None:
        return runner(obs, aux) if a.arch == 'X' else runner(obs)
    g = gen_fn(r) if gen_fn else None
    kw = dict(greedy=a.mode == 'greedy', generator=g)
    return actor(obs, aux, **kw) if a.arch == 'X' else actor(obs, **kw)


def classify(tr):
    alloc = tr.allocation.candidate_by_user_slot
    busy = bool((alloc >= 0).any())
    legal_add = bool(tr.legal_masks[..., 1:].any())
    if a.arch == 'X':
        legal_goal = bool(tr.goal_masks[:, 1:].any()); goal = bool((tr.goal_actions > 0).any())
        goal_rounds = int((tr.goal_actions > 0).sum())
    else:
        legal_goal = goal = False; goal_rounds = 0
    cls = 'busy' if busy else ('structural_empty' if not (legal_add or legal_goal) else 'stop_empty')
    return cls, goal, goal_rounds


def digest(tr):
    parts = [tr.allocation.candidate_by_user_slot, tr.actions]
    if a.arch == 'X':
        parts += [tr.goal_actions, tr.bundle_actions]
    return hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes() for p in parts)).hexdigest()[:16]


fall0 = getattr(actor, 'fallbacks', None)
ctx = torch.inference_mode() if a.impl != 'reference' or a.mode == 'greedy' else torch.no_grad()
per_obs = []
with ctx:
    for i in range(len(rows)):                                   # warm-up + decision record (untimed)
        for _ in range(a.warmup):
            tr = call(i)
        cls, goal, rounds = classify(tr)
        per_obs.append(dict(i=i, cohort=rows[i]['cohort'], tti=rows[i]['tti'], cell=rows[i]['cell'], cls=cls, goal_serving=goal,
                            goal_rounds=rounds, digest=digest(tr)))
    torch.cuda.synchronize(); REPLAYS.clear()
    calls_timed = 0
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(len(rows)):                                   # per-cell timing
        w, e = [], []
        for _ in range(a.reps):
            torch.cuda.synchronize(); t0 = time.perf_counter(); ev0.record()
            call(i)
            ev1.record(); torch.cuda.synchronize(); t1 = time.perf_counter()
            w.append(1e6 * (t1 - t0)); e.append(1e3 * ev0.elapsed_time(ev1)); calls_timed += 1
        per_obs[i].update(wall_us=w, event_us=e)
    slots = collections.defaultdict(list)
    for i, r in enumerate(rows):
        slots[(r['cohort'], r['tti'])].append(i)
    slot_rows = []
    for key in sorted(slots):                                    # sequential three-cell timing (directly measured)
        idx = sorted(slots[key], key=lambda j: rows[j]['cell'])
        w, e = [], []
        for _ in range(a.slot_reps):
            torch.cuda.synchronize(); t0 = time.perf_counter(); ev0.record()
            for j in idx:
                call(j)
            ev1.record(); torch.cuda.synchronize(); t1 = time.perf_counter()
            w.append(1e6 * (t1 - t0)); e.append(1e3 * ev0.elapsed_time(ev1)); calls_timed += len(idx)
        classes = [per_obs[j]['cls'] for j in idx]
        scls = 'busy' if 'busy' in classes else ('structural_empty' if all(c == 'structural_empty' for c in classes) else 'stop_empty')
        slot_rows.append(dict(cohort=key[0], tti=key[1], cells=len(idx), cls=scls, goal_serving=any(per_obs[j]['goal_serving'] for j in idx),
                              wall_us=w, event_us=e))
torch.cuda.CUDAGraph.replay = _orig_replay


def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def summ(samples):
    if not samples:
        return dict(n=0)
    return dict(n=len(samples), p50=pct(samples, .5), p95=pct(samples, .95), p99=pct(samples, .99), max=max(samples))


def group(items, key):
    out = {}
    for name in ('all', 'busy', 'structural_empty', 'stop_empty', 'goal_serving'):
        sel = [x for x in items if name == 'all' or (x['goal_serving'] if name == 'goal_serving' else x['cls'] == name)]
        out[name] = dict(unique=len(sel), wall_us=summ([v for x in sel for v in x[key]]),
                         event_us=summ([v for x in sel for v in x['event_us']]))
    return out


res = dict(arch=a.arch, impl=a.impl, mode=a.mode, tree=str(TREE), import_path=oran_scheduler.__file__,
           actor_class=f'{Cls.__module__}.{Cls.__name__}', actor_source=inspect.getsourcefile(Cls),
           inference_impl=getattr(actor, 'inference_impl', 'reference'), runner=(type(runner).__name__ if runner else None),
           graph_capture_s=capture_s, checkpoint=str(CKPT[a.arch]), weights_sha256=weights_sha,
           missing_keys=list(missing.missing_keys), unexpected_keys=list(missing.unexpected_keys),
           env={k: v for k, v in os.environ.items() if k.startswith('ORAN_') or k in ('CUBLAS_WORKSPACE_CONFIG', 'OMP_NUM_THREADS')},
           fallbacks_during_run=(getattr(actor, 'fallbacks', 0) - fall0) if fall0 is not None else None,
           graph_replays_timed=REPLAYS['replay'], calls_timed=calls_timed,
           gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
           unique_observations=len(rows), reps_per_observation=a.reps, unique_slots=len(slot_rows), reps_per_slot=a.slot_reps,
           per_cell=group(per_obs, 'wall_us'), sequential_three_cells=group(slot_rows, 'wall_us'),
           batched_three_cells='NOT IMPLEMENTED: the actor and its runners take one cell observation per call (fixed [10,...] shapes); not inferred',
           observations=[{k: v for k, v in x.items() if k not in ('wall_us', 'event_us')} for x in per_obs],
           per_obs_wall_p50=[pct(x['wall_us'], .5) for x in per_obs], slots=slot_rows)
Path(a.out).write_text(json.dumps(res, indent=1))
pc, sq = res['per_cell']['all'], res['sequential_three_cells']['all']
print(json.dumps(dict(arch=a.arch, impl=a.impl, mode=a.mode, cell_p50_us=pc['wall_us']['p50'], cell_event_p50_us=pc['event_us']['p50'],
                      seq3_p50_us=sq['wall_us']['p50'], seq3_p99_us=sq['wall_us']['p99'], fallbacks=res['fallbacks_during_run'],
                      replays=res['graph_replays_timed'], calls=calls_timed,
                      missing=len(res['missing_keys']), unexpected=len(res['unexpected_keys']))))
