#!/usr/bin/env python3
"""SIONNA / ENVIRONMENT timer (Stage 3f revision, boundary 3). X tree, all 21 cells active, 40 UEs/cell.

--mode replay (18 PRB): rebuild the captured cohort world (same layout/cohort seed, same duals) and REPLAY the recorded
  legal X actions: a replay actor returns the recorded native X trace for (TTI, cell) (no network evaluation), the unchanged
  production bridge freezes it, and the unchanged world steps. The replay is validated by requiring every TTI's world
  feedback (all 21 cells' reward/cost rows and per-UE ACK/deadline feedback) to equal the recorded trajectory bitwise.
--mode policy (18 or 273 PRB): the unchanged X-C snapshot actor (sampled) drives the world -- used for the bounded 273-PRB
  check (unchanged weights) where no recorded actions exist; actor time is measured and EXCLUDED from simulation time.

Components (CUDA-synchronised wrappers; exclusive times; nested channel calls are subtracted from their callers):
  channel_cir      Sionna UMa CIR generation            TemporalRadio._cir
  channel_ofdm     CIR -> OFDM frequency response        TemporalRadio.frequency minus its _cir
  report_publish   CSI report build (meas. error, SVD)   TemporalRadio.publish minus channel calls inside it
  decode           coupled interference / SINR decode    decode_coupled_frozen_plans minus channel calls inside it
  link             link abstraction (TBLER/ACK draw)     finalize_causal_whole_grant_links
  packet_harq      packet / HARQ / deadline advancement  Phase4JointWorld._commit_links
  sched_inputs     policy_inputs (public state, PF rank) [scheduler side: excluded from simulation]
  sched_bridge     act_portfolio_world for 21 cells      [scheduler side: actor + legality + grant; excluded]
  actor            actor forward inside sched_bridge     [policy mode only]
simulation_s = policy_step wall - sched_inputs - sched_bridge (the remainder includes small world bookkeeping, reported).
"""
import argparse, copyreg, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='replay', choices=['replay', 'policy']); ap.add_argument('--prbs', type=int, default=18)
ap.add_argument('--fixture', required=True); ap.add_argument('--cohort', type=int, default=0)
ap.add_argument('--ttis', type=int, default=16); ap.add_argument('--out', required=True)
a = ap.parse_args()
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import temporal_collection as TC
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy, PortfolioPhysicalTrajectoryCollector
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.simulator import phase4_temporal_radio as TR
from oran_scheduler.simulator import phase4_joint_world as JW
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap
from run_phase4_portfolio_world_smoke import ACTORS
dev = 'cuda:0'
FX = Path(a.fixture)
meta = json.loads((FX / 'capture_meta.json').read_text())
cfg = json.loads((X / 'configs/temporal/X_credit.json').read_text())
bootstrap(cfg['seed'], 'X')
saved = unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))
duals = WServiceDualController(); duals.load_state_dict(saved['duals'])
protocol = TemporalProtocol(**{**cfg['temporal'], 'active_cells': 21, 'users': 40, 'prbs': a.prbs})

# ------------------------------------------------------------------ component timers (exclusive, nested-aware)
EX = {}; STACK = []
def wrap(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t0 = time.perf_counter(); STACK.append(0.)
        try:
            return fn(*x, **k)
        finally:
            torch.cuda.synchronize(); dt = time.perf_counter() - t0; inner = STACK.pop()
            EX[label] = EX.get(label, 0.) + dt - inner
            if STACK: STACK[-1] += dt
    setattr(owner, name, w)
wrap(TR.TemporalRadio, '_cir', 'channel_cir')
wrap(TR.TemporalRadio, 'frequency', 'channel_ofdm')
wrap(TR.TemporalRadio, 'publish', 'report_publish')
wrap(JW, 'decode_coupled_frozen_plans', 'decode')
wrap(JW, 'finalize_causal_whole_grant_links', 'link')
wrap(JW.Phase4JointWorld, '_commit_links', 'packet_harq')
wrap(TC.TemporalWorld, 'policy_inputs', 'sched_inputs')

cur = {}
if a.mode == 'replay':
    if a.prbs != 18:
        sys.exit('recorded actions exist only for the 18-PRB capture')
    d = torch.load(FX / f'cohort{a.cohort}_trajectory.pt', map_location='cpu', weights_only=False)
    rec = d['trajectory'].records; cohort_seed = d['cohort_seed']

    class ReplayX(XCompletionBundleActor):
        """Returns the RECORDED native X trace for the current (TTI, cell); no network evaluation."""
        def forward(self, obs, aux, greedy=True, generator=None):
            return _tree_copy(rec[cur['t']].actors[cur['c']].native_trace, obs.ue.device)
    actor = ReplayX().to(dev)
else:
    cohort_seed = meta['cohorts'][a.cohort]['cohort_seed']
    actor = ACTORS['X']().to(dev); actor.load_state_dict(saved['learner']['modules']['actor']); actor.eval()
    wrap(actor, 'forward', 'actor')
_act = TC.act_portfolio_world
def act(**kw):
    cur['c'] = kw['serving_cell_index']
    return _act(**kw)
TC.act_portfolio_world = act
wrap(TC, 'act_portfolio_world', 'sched_bridge')

t0 = time.perf_counter()
world = TemporalWorld(protocol, layout_seed=cfg['seed'], cohort_seed=cohort_seed, prices=duals.snapshot(), version=duals.version, device=dev)
torch.cuda.synchronize(); setup_s = time.perf_counter() - t0
rows = []; feedback_equal = []; incompat = None
col = PortfolioPhysicalTrajectoryCollector('X')
with torch.no_grad():
    for t in range(min(a.ttis, protocol.total)):
        cur['t'] = t; EX.clear()
        torch.cuda.synchronize(); ts = time.perf_counter()
        try:
            tr, decisions, snaps = world.policy_step('X', actor, greedy=False, record=True)
        except Exception as e:                      # report the component where an incompatibility occurs
            import traceback
            incompat = dict(tti=t, error=f'{type(e).__name__}: {e}', where=traceback.extract_tb(e.__traceback__)[-1]._asdict() if hasattr(traceback.extract_tb(e.__traceback__)[-1], '_asdict') else str(traceback.extract_tb(e.__traceback__)[-3:]))
            break
        torch.cuda.synchronize(); wall = time.perf_counter() - ts
        col.append(tr, actors=snaps)
        comp = dict(EX)
        sched = comp.get('sched_inputs', 0.) + comp.get('sched_bridge', 0.) + comp.get('actor', 0.)
        named_sim = sum(comp.get(k, 0.) for k in ('channel_cir', 'channel_ofdm', 'report_publish', 'decode', 'link', 'packet_harq'))
        busy = sum(1 for c, dd in decisions.items() if bool((dd.allocation.candidate_by_user_slot >= 0).any()))
        site_busy = sum(1 for c in (0, 1, 2) if bool((decisions[c].allocation.candidate_by_user_slot >= 0).any()))
        rows.append(dict(cells_with_grant=busy, site_cells_with_grant=site_busy, tti=t, report_tti=protocol.report_time(t) == t if hasattr(protocol, 'report_time') else None, policy_step_wall_s=wall,
                         simulation_s=wall - sched, other_world_s=wall - sched - named_sim, components_s=comp))
        if a.mode == 'replay':
            last = col.freeze().records[-1] if False else None
        print(json.dumps({'tti': t, 'busy': busy, 'wall': round(wall, 3), 'sim': round(wall - sched, 3), **{k: round(v, 3) for k, v in comp.items()}}), flush=True)
if a.mode == 'replay' and rows:
    got = col._records                       # partial cohort: compare the appended records directly
    for t, g in enumerate(got):
        r0 = rec[t]
        feedback_equal.append(bool(torch.equal(g.feedback.cpu(), r0.feedback.cpu()) and
                                   ((g.ue_feedback is None and r0.ue_feedback is None) or torch.equal(g.ue_feedback.cpu(), r0.ue_feedback.cpu()))))
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None
sim = [r['simulation_s'] for r in rows]
keys = sorted({k for r in rows for k in r['components_s']})
res = dict(mode=a.mode, prbs=a.prbs, rbgs=18, active_cells=21, users_per_cell=40, cohort=a.cohort, cohort_seed=cohort_seed,
           geometry_sc_spans=list(world.radio.geometry.sc_spans), nominal_sc_per_rbg=world.radio.geometry.nominal_sc_per_rbg,
           world_setup_s=setup_s, ttis=len(rows), air_time_per_tti_s=0.0005,
           simulation_s_per_tti=dict(mean=(sum(sim) / len(sim) if sim else None), p50=q(sim, .5), max=(max(sim) if sim else None)),
           component_mean_s={k: sum(r['components_s'].get(k, 0.) for r in rows) / max(1, len(rows)) for k in keys},
           replay_feedback_bitwise=(f'{sum(feedback_equal)}/{len(feedback_equal)}' if a.mode == 'replay' else None),
           incompatibility=incompat, peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20, gpu=torch.cuda.get_device_name(0), rows=rows)
Path(a.out).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'geometry_sc_spans')}, default=str))
