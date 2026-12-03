#!/usr/bin/env python3
"""PASS 1 (behaviour-preserving inference optimization) one-cell timer, derived from the C1 timer.
--impl reference: native actor (as C1). --impl fast: the optimization tree's eager fast actor. --impl graph: fast actor + its
full-decision CUDA-graph runner. B always goes through the native act_portfolio_world; for graph the actor passed in is a
weight-sharing subclass instance whose forward calls the runner. Per-slot digests (allocation, actions, raw scores) for parity.

Inputs: recorded fixture of one serving cell (capture_cell0.py): its Phase4WorldState (40 UEs, 18 RBGs, own HARQ/queues),
its own 40x18 published rates, SU-PF ranking inputs. Prepared outside every timer.

A  PURE ACTOR: prepared one-cell inputs already on the device -> the actor's final trace (complete decision; for X every goal,
   bundle and residual round that executes). Excludes everything else.
B  ONE-CELL SCHEDULER LATENCY: the cell's observation resident on the HOST -> its VALIDATED allocation on the device, through
   the NATIVE one-cell entry point act_portfolio_world: SU-PF shortlist ranking from the cell's own rates (R/W/S/X), H2D of the
   cell's state/rates, from_phase4 feature construction, X public-aux construction, actor, HARQ retry merge, identity /
   eligibility / RBG validity checks, validate_cell_allocation -> DownlinkSchedulingDecision. Endpoint: that native
   DownlinkSchedulingDecision object (allocation [8,18] int64 on the GPU + candidate ids on the host), after CUDA sync.
   The published (network-wide) report is replaced by a sentinel, so B provably never reads it; grant construction
   (rank override + freeze_transmitter_from_report) is NOT in B.
Both timers: torch.cuda.synchronize() before and after; perf_counter wall + CUDA events (completed GPU work).
Verification (separate, untimed, hooked pass): module input shapes, suspicious multi-cell axes, call counts, cell ids, output shape.
"""
import argparse, collections, copy, copyreg, hashlib, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser()
ap.add_argument('--arch', required=True, choices=['X', 'R', 'T', 'W', 'S'])
ap.add_argument('--tree', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--label', required=True)
ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--reps', type=int, default=30); ap.add_argument('--warmup', type=int, default=3)
ap.add_argument('--impl', default='reference', choices=['reference', 'fast', 'graph'])
ap.add_argument('--fast-bridge', action='store_true', help='exact host-snapshot transcription of bridge_r_action (bench/fast_bridge.py)')
ap.add_argument('--b-state', default='device', choices=['device', 'host'], help='device = C1 contract (whole cell state pre-copied to GPU inside B); host = pass the host-resident state to the native act_portfolio_world, which moves only what it needs')
a = ap.parse_args()
TREE = Path(a.tree).resolve()
for p in (TREE / 'scripts', TREE / 'src', TREE): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1'))); torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
import oran_scheduler
from oran_scheduler.rl.portfolio import world_policy as WP
from oran_scheduler.simulator import phase6_r_phy_bridge as PB
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
dev = torch.device('cuda:0')
if a.fast_bridge:
    import fast_bridge; fast_bridge.install()

# ------------------------------------------------------------------ actor + weights
FAST = a.impl != 'reference'
if a.arch == 'X' and FAST:
    from oran_scheduler.rl.portfolio.x_fast import XCompletionBundleActorFast
    actor = XCompletionBundleActorFast().to(dev)
elif a.arch == 'X':
    from run_phase4_portfolio_world_smoke import ACTORS
    actor = ACTORS['X']().to(dev)
elif a.arch == 'R' and FAST:
    from oran_scheduler.rl.phase6_r_fast import RRelationalActorFast
    actor = RRelationalActorFast().to(dev)
elif a.arch == 'T' and FAST:
    from oran_scheduler.rl.portfolio.t_fast import TTwoLevelFast
    actor = TTwoLevelFast().to(dev)
elif a.arch == 'S' and FAST:
    from oran_scheduler.rl.portfolio.s_fast import SConditionalActorFast
    actor = SConditionalActorFast().to(dev)
elif a.arch == 'S':
    from oran_scheduler.rl.portfolio.s_actor import SConditionalActor          # pilot D3b flat actor; native categorical argmax
    actor = SConditionalActor().to(dev)
else:
    from oran_scheduler.rl.portfolio.rwt.runtime import make_actor
    actor = make_actor(a.arch, dev)
raw = torch.load(a.ckpt, map_location='cpu', weights_only=False)
if isinstance(raw, dict) and 'learner' in raw:
    L = raw['learner'] if isinstance(raw['learner'], dict) and ('modules' in raw['learner'] or 'actor' in raw['learner']) else unpack(raw)['learner']
    if not isinstance(L.get('actor', L.get('modules')), dict): L = unpack(raw)['learner']
    sd = L['modules']['actor'] if 'modules' in L else L['actor']
elif isinstance(raw, dict) and all(isinstance(v, torch.Tensor) for v in raw.values()):
    sd = raw                                                         # bare actor state_dict (X initial weights)
else:
    sd = unpack(raw)['learner']['modules']['actor']
actor.load_state_dict(sd, strict=True); actor.eval()
if FAST: actor.requires_grad_(False)
REPLAYS = collections.Counter()
_orig_replay = torch.cuda.CUDAGraph.replay
def _counting_replay(self):
    REPLAYS['replay'] += 1; return _orig_replay(self)
torch.cuda.CUDAGraph.replay = _counting_replay
runner = None; capture_s = None; mem_before = torch.cuda.memory_allocated()
if a.impl == 'graph':
    t_cap = time.perf_counter()
    if a.arch == 'R':
        from oran_scheduler.rl.phase6_r_fast import RCudaGraphGreedy; runner = RCudaGraphGreedy(actor)
        gcall = lambda self, obs, greedy=True, generator=None, **k: runner(obs)
    elif a.arch == 'W':
        from oran_scheduler.rl.portfolio.w_actor import WCudaGraphGreedy; runner = WCudaGraphGreedy(actor)
        gcall = lambda self, obs, greedy=True, generator=None, **k: runner(obs)
    elif a.arch == 'S':
        from oran_scheduler.rl.portfolio.s_fast_runners import SCudaGraphGreedy; runner = SCudaGraphGreedy(actor, 'categorical')
        gcall = lambda self, obs, greedy=True, generator=None, **k: runner(obs)
    elif a.arch == 'X':
        from oran_scheduler.rl.portfolio.x_fast import XCudaGraphGreedy; runner = XCudaGraphGreedy(actor)
        gcall = lambda self, obs, aux, greedy=True, generator=None, **k: runner(obs, aux)
    elif a.arch == 'T':
        from oran_scheduler.rl.portfolio.t_fast import TCudaGraphGreedy; runner = TCudaGraphGreedy(actor)
        gcall = lambda self, full, greedy=True, generator=None, required_retries=(), **k: runner(full, required_retries=required_retries)
    torch.cuda.synchronize(); capture_s = time.perf_counter() - t_cap
    Wrapped = type(type(actor).__name__ + 'GraphCall', (type(actor),), {'forward': gcall})
    gactor = Wrapped.__new__(Wrapped); gactor.__dict__ = actor.__dict__          # shares weights/buffers; passes isinstance checks
mem_after_capture = torch.cuda.memory_allocated()
weights_sha = hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in actor.state_dict().values())).hexdigest()
Cls = type(actor)
RUN = gactor if a.impl == 'graph' else actor

# ------------------------------------------------------------------ fixture (prepared outside timers)
FX = torch.load(a.fixture, map_location='cpu', weights_only=False); rows = FX['rows']; CELL = FX['meta']['cell']
assert all(r['cell'] == CELL for r in rows)
SRC_RATE = 'published:temporal-uma-noisy-svd-cqi4'


class ReportSentinel:                                                # proves B never reads the published report
    reads = 0
    def __getattr__(self, name):
        ReportSentinel.reads += 1
        raise AttributeError(name)


SENT = ReportSentinel()
LAST = {}
_DSD = PB.DownlinkSchedulingDecision
def _record_decision(*x, **k):                                       # the native validated decision object (endpoint of B)
    d = _DSD(*x, **k); LAST['decision'] = d; return d
PB.DownlinkSchedulingDecision = _record_decision
COUNT = collections.Counter()
def counted(owner, name):
    fn = getattr(owner, name)
    def w(*x, **k):
        COUNT[name] += 1; return fn(*x, **k)
    setattr(owner, name, w)
for mod, names in ((WP, ('from_phase4', 'shortlist_with_required_retries', 'bridge_portfolio_action', 'x_public_aux_from_state')),
                   (PB, ('freeze_transmitter_from_report', 'validate_cell_allocation'))):
    for n in names:
        if hasattr(mod, n): counted(mod, n)
_fwd = Cls.forward
def counted_forward(self, *x, **k):
    COUNT['actor_forward'] += 1; return _fwd(self, *x, **k)
Cls.forward = counted_forward


def pf_shortlist(r):                                                 # == TemporalWorld.policy_inputs ranking, from the cell's own rates
    score = r['rates'].mean(dim=1).cpu().tolist(); av = r['pf_averages']; fl = r['pf_floor']; elig = r['state'].tensors.eligible
    return sorted((u for u in range(40) if elig[u]), key=lambda u: (-score[u] / max(fl, av[u]), u))


def data_re(r):
    return torch.tensor([(b - a_) * 13 for a_, b in r['sc_spans']], dtype=r['rates'].dtype)


def call_B(r):
    """Host-resident one-cell observation -> native validated allocation (device). Returns the decision."""
    ids = () if a.arch == 'T' else tuple(pf_shortlist(r))
    state = r['state'] if a.b_state == 'host' else _tree_copy(r['state'], dev)
    extra = {}
    if a.arch == 'X':
        full = r['rates'].new_zeros(40, 18); full[:40] = r['rates']
        extra = dict(x_rates=full.to(dev), x_rate_source=SRC_RATE, x_data_re_per_rbg=data_re(r).to(dev))
    LAST.clear()
    try:
        WP.act_portfolio_world(architecture=a.arch, actor=RUN, state=state, reported_csi=SENT, local_to_global=r['mapping'],
                               serving_cell_index=r['cell'], tx_power_w=r['power'], noise_power_w=r['noise'],
                               subcarriers_per_rbg=r['nominal_sc_per_rbg'], rbg_subcarrier_spans=r['sc_spans'],
                               shortlist=ids, greedy=True, generator=None, **extra)
    except TypeError as e:
        if 'Published CSI must be' not in str(e):                   # busy cell: bridge stops right after the validated decision
            raise
    return LAST['decision'], ids


def stage_A(r):
    """Untimed preparation of A's device-resident inputs, exactly as act_portfolio_world builds them."""
    state = _tree_copy(r['state'], dev)
    if a.arch == 'T':
        full = WP.replace(state.tensors, **{f.name: getattr(state.tensors, f.name).to(dev) for f in WP.fields(state.tensors)
                                            if isinstance(getattr(state.tensors, f.name), torch.Tensor)})
        mand = tuple(int(x.ue_index) for x in state.retry_reservations)
        return (lambda: runner(full, required_retries=mand)) if runner else (lambda: actor(full, greedy=True, generator=None, required_retries=mand))
    ids = PB.shortlist_with_required_retries(state, tuple(r['ids']))
    obs = from_phase4(state.tensors, ids).to(dev)
    if a.arch == 'X':
        from oran_scheduler.rl.portfolio.x_actor import x_public_aux_from_state
        full = r['rates'].new_zeros(40, 18); full[:40] = r['rates']
        aux = x_public_aux_from_state(state=state, obs=obs, reported_rates=full.to(dev), rate_source=SRC_RATE,
                                      data_re_per_rbg=data_re(r).to(dev))
        return (lambda: runner(obs, aux)) if runner else (lambda: actor(obs, aux, greedy=True, generator=None))
    return (lambda: runner(obs)) if runner else (lambda: actor(obs, greedy=True, generator=None))


def trace_info(tr):
    alloc = tr.allocation.candidate_by_user_slot if hasattr(tr, 'allocation') else tr.allocation_trace.allocation.candidate_by_user_slot
    d = dict(alloc_shape=list(alloc.shape), busy=bool((alloc >= 0).any()), scheduled_cells=int(bool((alloc >= 0).any())))
    if a.arch == 'X':
        d.update(goal_rounds=int((tr.goal_actions > 0).sum()), goal_genuine=int(tr.goal_masks[:, 1:].any(-1).sum()),
                 bundle_rounds=int((tr.bundle_actions > 0).sum()), residual_adds=int((tr.actions > 0).sum()),
                 residual_genuine=int((tr.legal_masks[..., 0] & tr.legal_masks[..., 1:].any(-1)).sum()))
    elif a.arch in ('R', 'T'):
        t = tr if a.arch == 'R' else tr.allocation_trace
        d.update(stage_genuine=int(t.legal_masks[..., 1:].any(-1).sum()), stage_adds=int((t.actions > 0).sum()))
        if a.arch == 'T':
            d.update(selected=len(tr.selected_ids))
    else:
        d.update(group_actions=int((tr.actions > 0).sum()))
    h = hashlib.sha256(alloc.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
    sc = []
    for n in ('actions', 'legal_masks', 'stage_logp', 'logp', 'component_logps', 'categorical_logits', 'goal_actions', 'bundle_actions', 'goal_masks'):
        for obj in (tr, getattr(tr, 'allocation_trace', None), getattr(tr, 'subset', None)):
            v = getattr(obj, n, None) if obj is not None else None
            if isinstance(v, torch.Tensor): sc.append(n.encode() + v.detach().float().cpu().contiguous().numpy().tobytes() if v.dtype.is_floating_point else n.encode() + v.detach().cpu().contiguous().numpy().tobytes())
    d['score_digest'] = hashlib.sha256(b''.join(sc)).hexdigest()[:16]
    d['actions_digest'] = hashlib.sha256(tr.actions.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16] if hasattr(tr, 'actions') else None
    return d, h


# ------------------------------------------------------------------ verification pass (untimed, hooked)
SUSPECT = {21, 63, 120, 840}
shapes = collections.Counter(); suspect_hits = []
def pre_hook(mod, args, kwargs=None):
    for x in list(args) + list((kwargs or {}).values()):
        if isinstance(x, torch.Tensor):
            shapes[(type(mod).__name__, tuple(x.shape))] += 1
            if SUSPECT & set(x.shape): suspect_hits.append((type(mod).__name__, tuple(x.shape)))
verify = []
with torch.inference_mode():
    hooks = [m.register_forward_pre_hook(pre_hook, with_kwargs=True) for m in actor.modules()] if a.impl == 'reference' else []
    for i, r in enumerate(rows):
        COUNT.clear(); ReportSentinel.reads = 0
        st = r['state']
        state_shapes = {f'{n}': list(v.shape) for n, v in vars(st.tensors).items() if isinstance(v, torch.Tensor)}
        dec, ids = call_B(r)
        torch.cuda.synchronize()
        alloc = dec.allocation.candidate_by_user_slot
        verify.append(dict(i=i, seed=r['seed'], tti=r['tti'], input_cell=r['cell'], output_cells=[r['cell']],
                           shortlist_matches_recorded=(a.arch == 'T' or ids == tuple(r['ids'])),
                           output_shape=list(alloc.shape), output_device=str(alloc.device), counts=dict(COUNT),
                           report_reads=ReportSentinel.reads, state_tensor_shapes=state_shapes if i == 0 else None))
    for h in hooks: h.remove()
bad = [v for v in verify if (a.impl != 'graph' and v['counts'].get('actor_forward') != 1) or v['counts'].get('freeze_transmitter_from_report', 0)
       or v['report_reads'] or v['output_shape'] != [8, 18] or not v['shortlist_matches_recorded']
       or v['counts'].get('bridge_portfolio_action') != 1]
state_multicell = {k: s for k, s in verify[0]['state_tensor_shapes'].items() if SUSPECT & set(s)}

# ------------------------------------------------------------------ STAGE ATTRIBUTION (instrumented, separate run)
import statistics
ST = collections.defaultdict(list)
def stage(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try: return fn(*x, **k)
        finally: torch.cuda.synchronize(); ST[label].append(1e6 * (time.perf_counter() - t))
    setattr(owner, name, w)
stage(WP, 'shortlist_with_required_retries', 'retry_shortlist')
stage(WP, 'from_phase4', 'from_phase4_features')
if hasattr(WP, 'x_public_aux_from_state'): stage(WP, 'x_public_aux_from_state', 'x_aux')
stage(WP, 'bridge_portfolio_action', 'bridge_merge_checks')
_pf = pf_shortlist
def pf_t(r):
    torch.cuda.synchronize(); t = time.perf_counter(); out = _pf(r); torch.cuda.synchronize(); ST['pf_ranking'].append(1e6 * (time.perf_counter() - t)); return out
pf_shortlist = pf_t
_tc = _tree_copy
def tc_t(v, d):
    torch.cuda.synchronize(); t = time.perf_counter(); out = _tc(v, d); torch.cuda.synchronize(); ST['state_h2d_copy'].append(1e6 * (time.perf_counter() - t)); return out
_tree_copy = tc_t
_run_fwd = type(RUN).forward
def fwd_t(self, *x, **k):
    torch.cuda.synchronize(); t = time.perf_counter()
    try: return _run_fwd(self, *x, **k)
    finally: torch.cuda.synchronize(); ST['actor'].append(1e6 * (time.perf_counter() - t))
type(RUN).forward = fwd_t
TOT = []
with torch.inference_mode():
    for r in rows:
        for _ in range(3): call_B(r)
    ST.clear()
    for r in rows:
        for _ in range(10):
            torch.cuda.synchronize(); t = time.perf_counter(); call_B(r); torch.cuda.synchronize(); TOT.append(1e6 * (time.perf_counter() - t))
med = {k: statistics.median(v) / 1e3 for k, v in ST.items()}
tot = statistics.median(TOT) / 1e3
out = dict(label=a.label, arch=a.arch, impl=a.impl, b_state=a.b_state, gpu=torch.cuda.get_device_name(0), B_total_median_ms=tot,
           stage_median_ms=med, unattributed_ms=tot - sum(med.values()), note='instrumented attribution run (sync between stages); not a headline timing')
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out))
