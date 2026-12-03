#!/usr/bin/env python3
"""Stage 4b: paired closed-loop X-C site-adaptation experiment (one arm per process; resumable per cohort).

Seven-site, 21-cell temporal world (X tree, 18 PRB, 40 UEs/cell). Every cell is scheduled by the X-C starting policy;
cells 0-2 (site 0) are scheduled by `site_actor`, the other 18 cells by `rest_actor` (never changes). A site-0 X-C learner
(IndependentLearner('X'), temporal.active_cells = 3: credit uses only cells 0-2) is updated at every closed cohort from
the site's own records (actors filtered to cells 0-2). The ONLY difference between arms:
  --arm adapt  : an accepted update is ACTIVATED (copied into site_actor) at the activation slot given by the clock;
  --arm frozen : updates are computed identically but never published to the scheduler.
Clock: --mode accelerated -> activation at the first slot of the next cohort (documented boundary, feedback mature at
cohort close); --mode deployment --delay-slots D -> activation at publish = cohort close + D slots (+1 pickup); the
scheduler keeps the old weights until then.
Matched across arms (by construction, verified): layout seed, cohort seeds, event-seeded arrivals, event-seeded channels,
per-(cell, TTI) link-abstraction RNG, per-(cohort seed, arch, cell, TTI) action-sampling generator, decoder (sampled X-C
behaviour decoder for collection AND evaluation), fixed dual prices, initial learner/optimizer/credit/RNG state.
"""
import argparse, copy, copyreg, hashlib, json, os, sys, time, types
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['adapt', 'frozen']); ap.add_argument('--out', required=True)
ap.add_argument('--mode', default='accelerated', choices=['accelerated', 'deployment']); ap.add_argument('--delay-slots', type=int, default=39400)
ap.add_argument('--indices', default='40,41,42'); ap.add_argument('--p-pre', type=float, default=0.35); ap.add_argument('--p-post', type=float, default=0.60)
ap.add_argument('--shift-at', type=int, default=1, help='cohort position where the shift starts')
ap.add_argument('--ttis', type=int, default=0, help='debug: limit TTIs per cohort (0 = full cohort)')
a = ap.parse_args()
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import temporal_collection as TC
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTrajectoryCollector
from oran_scheduler.rl.portfolio.network_models import capture_public_frame
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, capture_rng, restore_rng
from run_phase4_portfolio_world_smoke import ACTORS

SITE = (0, 1, 2); dev = 'cuda:0'; SLOTS = 16
OUT = Path(a.out) / a.arm; OUT.mkdir(parents=True, exist_ok=True)
SNAP = Path.home() / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/cand_b0/checkpoint.pt'
cfg = json.loads((X / 'configs/temporal/X_credit.json').read_text())
fp = source_fingerprint(X)
assert fp == '0a4f8f8c5ed684b62d72270b598de93425ec5e1210be8e94d36ee3feb4cba04e', fp
indices = [int(x) for x in a.indices.split(',')]
RESERVED = {25790023, 25791032, 25792041, 25793050}
seeds = [cfg['seed'] + 1009 * i for i in indices]
assert not RESERVED & set(seeds)
sha = lambda sd: hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in sd.values())).hexdigest()

# ------------------------------------------------------------------ identical initial state in both arms
bootstrap(cfg['seed'], 'X')
saved = unpack(torch.load(SNAP, map_location='cpu', weights_only=False))
duals = WServiceDualController(); duals.load_state_dict(saved['duals'])
rest_actor = ACTORS['X']().to(dev); rest_actor.load_state_dict(saved['learner']['modules']['actor']); rest_actor.eval()
site_actor = ACTORS['X']().to(dev); site_actor.load_state_dict(saved['learner']['modules']['actor']); site_actor.eval()
cfg_site = json.loads(json.dumps(cfg)); cfg_site['temporal']['active_cells'] = 3; cfg_site['active_cells'] = 3
learn_actor = ACTORS['X']().to(dev)
learner = IndependentLearner('X', learn_actor, cfg_site)
learn_actor.load_state_dict(saved['learner']['modules']['actor'])
learner.optimizers['actor'].load_state_dict(copy.deepcopy(saved['learner']['optimizers']['actor']))
learner.world_ttis = saved['learner']['world_ttis']; learner.version = saved['learner']['version']
if 'rng' in saved: restore_rng(saved['rng'])
initial_sha = sha(site_actor.state_dict())
state = dict(harness_version='s4b-v2 (ledger reconstruction, csi digests, rng-forked updates, bounded frozen shadow)', arm=a.arm, mode=a.mode, delay_slots=a.delay_slots, source_fingerprint=fp, checkpoint=str(SNAP), initial_actor_sha=initial_sha,
             indices=indices, cohort_seeds=seeds, p_pre=a.p_pre, p_post=a.p_post, shift_at=a.shift_at, cohorts=[], events=[],
             site_version=0, learner_version=0, pending=None)

# ------------------------------------------------------------------ resume
ck = OUT / 'resume.pt'
if ck.exists():
    r = torch.load(ck, map_location='cpu', weights_only=False)
    state = r['state']; site_actor.load_state_dict(r['site_actor'])
    learn_actor.load_state_dict(r['learn_actor']); learner.optimizers['actor'].load_state_dict(r['opt'])
    if r.get('credit') is not None: learner.x_credit_window.load_state_dict(r['credit'])
    learner.world_ttis, learner.version = r['world_ttis'], r['version']
    restore_rng(r['rng'])
    print('resumed after', len(state['cohorts']), 'cohorts', flush=True)

# ------------------------------------------------------------------ per-cell actor routing + decision log
_act = TC.act_portfolio_world
DEC = []; CSI = []
def act(**kw):
    c = kw['serving_cell_index']
    if c == 0:                                          # published report rows of the site's UEs (exogenous channel input)
        CSI.append(hashlib.sha256(kw['reported_csi'].csi_snapshot[:, :120].detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16])
    if c in SITE:
        kw['actor'] = site_actor
    step = _act(**kw)
    if c in SITE:
        alloc = step.physical_action.physical.decision.allocation.candidate_by_user_slot
        DEC.append((c, hashlib.sha256(alloc.detach().cpu().numpy().tobytes()).hexdigest()[:16]))
    return step
TC.act_portfolio_world = act


def cohort_metrics(world):
    closed = [world.net.cells[c].world.closed for c in range(21)]
    def cell(x):
        tim_cls = [x.offered_by_class[k] - x.failed_by_class[k] for k in range(3)]
        assert x.offered_bytes == x.timely_bytes + x.failed_bytes and sum(tim_cls) == x.timely_bytes
        return dict(offered=x.offered_bytes, timely=x.timely_bytes, failed=x.failed_bytes, packets=x.original_packet_count,
                    offered_by_class=list(x.offered_by_class), timely_by_class=tim_cls, failed_by_class=list(x.failed_by_class),
                    offered_by_ue_sha=hashlib.sha256(str(x.offered_by_ue).encode()).hexdigest()[:16])
    cells = {c: cell(closed[c]) for c in range(21)}
    for c in SITE:                                      # independent reconstruction from the per-packet ledger
      try:
        rows = world.net.cells[c].world.packet_world.records()
        led = dict(offered=0, timely=0, expired=0, overflow=0, unresolved=0, by_class={k: dict(offered=0, timely=0, expired=0) for k in range(3)},
                   timely_completion_delay_ttis={}, arrivals_by_tti={})
        for r in rows:
            o = r.offer; k = o.ue_index % 3; led['offered'] += o.size_bytes; led['by_class'][k]['offered'] += o.size_bytes
            led['arrivals_by_tti'][o.arrival_tti] = led['arrivals_by_tti'].get(o.arrival_tti, 0) + o.size_bytes
            if r.timely_completion_ack_tti is not None:
                led['timely'] += o.size_bytes; led['by_class'][k]['timely'] += o.size_bytes
                dly = r.timely_completion_ack_tti - o.arrival_tti; led['timely_completion_delay_ttis'][dly] = led['timely_completion_delay_ttis'].get(dly, 0) + 1
            elif r.failed_original_tti is not None:
                if not o.admitted: led['overflow'] += o.size_bytes
                else: led['expired'] += o.size_bytes; led['by_class'][k]['expired'] += o.size_bytes
            else:
                led['unresolved'] += o.size_bytes
        led['matches_closed_cohort'] = (led['offered'] == cells[c]['offered'] and led['timely'] == cells[c]['timely']
                                        and led['expired'] + led['overflow'] == cells[c]['failed'] and led['unresolved'] == 0)
        cells[c]['ledger'] = led
      except Exception as e:
        cells[c]['ledger'] = dict(error=f'{type(e).__name__}: {e}')
    site = {k: sum(cells[c][k] for c in SITE) for k in ('offered', 'timely', 'failed', 'packets')}
    site['by_class'] = {k: dict(offered=sum(cells[c]['offered_by_class'][k] for c in SITE), timely=sum(cells[c]['timely_by_class'][k] for c in SITE)) for k in range(3)}
    world_tot = {k: sum(cells[c][k] for c in range(21)) for k in ('offered', 'timely', 'failed')}
    return dict(cells=cells, site=site, world=world_tot)


for pos in range(len(state['cohorts']), len(indices)):
    idx, cs = indices[pos], seeds[pos]
    p_arr = a.p_post if pos >= a.shift_at else a.p_pre
    slot0 = pos * SLOTS
    # ---- activation check at the cohort's first slot (accelerated: pending update becomes active here)
    pend = state['pending']
    if pend is not None and a.arm == 'adapt' and pend['first_use_slot'] <= slot0:
        site_actor.load_state_dict({k: v.to(dev) for k, v in pend['weights'].items()}); state['site_version'] = pend['version']
        state['events'].append(dict(slot=slot0, event='activate', version=pend['version'], weights_sha=pend['sha'],
                                    sample_age_slots=slot0 - pend['collect_end_slot'], note='first scheduler use of new site-0 weights'))
        state['pending'] = None
    elif pend is not None and a.arm == 'frozen':
        state['events'].append(dict(slot=slot0, event='not_activated (frozen arm, no publication)', version=pend['version'], weights_sha=pend['sha']))
        state['pending'] = None
    elif pend is not None:
        state['events'].append(dict(slot=slot0, event='still_pending (deployment cadence)', first_use_slot=pend['first_use_slot']))
    protocol = TemporalProtocol(**{**cfg['temporal'], 'active_cells': 21, 'users': 40, 'arrival_probability': p_arr})
    world = TemporalWorld(protocol, layout_seed=cfg['seed'], cohort_seed=cs, prices=duals.snapshot(), version=duals.version, device=dev)
    col = PortfolioPhysicalTrajectoryCollector('X'); frames = []; DEC.clear(); CSI.clear(); wall = []
    site_sha_used = sha(site_actor.state_dict())
    n = protocol.total if not a.ttis else min(a.ttis, protocol.total)
    with torch.no_grad():
        for t in range(n):
            frames.append(capture_public_frame(world.net.states))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            tr, decisions, snaps = world.policy_step('X', rest_actor, greedy=False, record=True)
            torch.cuda.synchronize(); wall.append(time.perf_counter() - t0)
            col.append(tr, actors=snaps)
            print(json.dumps(dict(arm=a.arm, cohort=pos, tti=t, wall=round(wall[-1], 2))), flush=True)
    m = cohort_metrics(world) if n == protocol.total else None
    rec = dict(position=pos, index=idx, cohort_seed=cs, arrival_probability=p_arr, slot_range=[slot0, slot0 + n], site_policy_sha=site_sha_used,
               site_version=state['site_version'], decisions=list(DEC), csi_digests=list(CSI), metrics=m, tti_wall_s=wall)
    if n == protocol.total:
      try:
        _ue = [r.ue_feedback[:3].tolist() for r in col._records]            # per-TTI per-UE timely/failed bytes, site cells
        rec['site_ue_feedback_sha_by_tti'] = [hashlib.sha256(json.dumps(x).encode()).hexdigest()[:16] for x in _ue]
        rec['site_ue_feedback'] = _ue
      except Exception as e:
        rec['site_ue_feedback_error'] = f'{type(e).__name__}: {e}'
    state['events'].append(dict(slot=slot0, event='collect_start', cohort=pos, version=state['site_version']))
    state['events'].append(dict(slot=slot0 + n, event='cohort_closed_feedback_mature', cohort=pos))
    # ---- site-0 learner: own three cells only, behaviour version = site_version
    upd_info = None
    if n == protocol.total:
        traj = col.freeze()
        site_tr = replace(traj, records=tuple(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}) for r in traj.records))
        assert all(set(r.actors) <= set(SITE) for r in site_tr.records)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        shadow_done = a.arm == 'frozen' and state['learner_version'] >= 1
        if shadow_done:
            upd, err = {}, 'not attempted: frozen arm serves v0; its shadow learner (v1) is not trained further (would be rejected by the behaviour check)'
        else:
            try:
                with torch.random.fork_rng(devices=[0]):     # learner cannot perturb serving-side global RNG
                    upd = learner.update(site_tr, tuple(frames), duals.snapshot(), cohort_seed=cs)
                err = None
            except ValueError as e:                          # production guard (e.g. behaviour-version mismatch) -> recorded
                upd, err = {}, f'{type(e).__name__}: {e}'
        torch.cuda.synchronize(); upd_s = time.perf_counter() - t0
        rows = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
        accepted = bool(rows) and all(r.get('accepted') for r in rows)
        new_sha = sha(learn_actor.state_dict())
        gate = upd.get('x_gate') or {}
        upd_info = dict(update_seconds=upd_s, error=err, decision=gate.get('decision'), epochs=len(rows), accepted=[r.get('accepted') for r in rows],
                        reasons=[r.get('reason') for r in rows if r.get('reason')], learner_weights_sha=new_sha,
                        behaviour_version=state['site_version'], learner_version_before=state['learner_version'],
                        site_records=sum(len(r.actors) for r in site_tr.records), genuine=sum(int(s.genuine.sum()) for r in site_tr.records for s in r.actors.values()))
        state['events'].append(dict(slot=slot0 + n, event='update_attempt', cohort=pos, **{k: upd_info[k] for k in ('decision', 'accepted', 'error', 'learner_weights_sha', 'update_seconds')}))
        if accepted:
            state['learner_version'] += 1
            first_use = slot0 + n if a.mode == 'accelerated' else slot0 + n + a.delay_slots + 1
            state['pending'] = dict(version=state['learner_version'], sha=new_sha, collect_end_slot=slot0 + n, first_use_slot=first_use,
                                    weights={k: v.detach().cpu().clone() for k, v in learn_actor.state_dict().items()})
            state['events'].append(dict(slot=slot0 + n, event='publish' if a.arm == 'adapt' else 'computed_not_published', version=state['learner_version'],
                                        first_eligible_use_slot=first_use if a.arm == 'adapt' else None))
    rec['update'] = upd_info
    state['cohorts'].append(rec)
    torch.save(dict(state=state, site_actor={k: v.cpu() for k, v in site_actor.state_dict().items()}, learn_actor={k: v.cpu() for k, v in learn_actor.state_dict().items()},
                    opt=learner.optimizers['actor'].state_dict(), credit=(learner.x_credit_window.state_dict() if learner.x_credit_window is not None else None),
                    world_ttis=learner.world_ttis, version=learner.version, rng=capture_rng(), learner={}), ck)
    (OUT / 'arm.json').write_text(json.dumps({k: v for k, v in state.items() if k != 'pending'} | dict(pending=(None if state['pending'] is None else {k: v for k, v in state['pending'].items() if k != 'weights'})), indent=1, default=str))
    print(json.dumps(dict(arm=a.arm, cohort=pos, site=(m or {}).get('site'), update=upd_info), default=str), flush=True)
print('ARM DONE', a.arm, flush=True)
