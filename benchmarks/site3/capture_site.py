#!/usr/bin/env python3
"""Capture a three-cell SITE workload from a full 21-cell physical world (Stage 3f).

* Site 0 = cells {0,1,2} (co-sited: identical bs_loc, sector azimuths 60/180/300 deg; centre site of 7).
* ALL 21 cells active (other six sites transmit -> real inter-site interference at site 0), 40 UEs/cell, 18 PRBs/RBGs
  (the deployed models are fixed to 18 RBG distributions; 273 PRB is NOT supported without a model change ->
  REDUCED-BAND fixture), slot 0.5 ms (tti_duration_s enforced by the causal PHY).
* Behaviour policy on every cell: the X-C actor (12-cohort pilot snapshot cand_b0, loaded non-strictly: LABELLED),
  sampled (greedy=False) with the production per-(seed, arch, cell, TTI) policy generator.
* Records, per TTI: for each SITE cell the exact act_portfolio_world inputs and outputs (local state, published report,
  mapping, rates, generator seed) for scheduling replay; the full PortfolioPhysicalTrajectory + public frames for the
  learner; per-site packet / feedback summaries; wall time of each physical TTI (Sionna etc.).
Frozen X source (fingerprint verified) is imported read-only; nothing is modified.
"""
import argparse, copy, copyreg, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
SNAP = Path.home() / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/cand_b0/checkpoint.pt'
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cohorts', type=int, default=2)
ap.add_argument('--seed-offset', type=int, default=0)
ap.add_argument('--start-index', type=int, default=12, help='first cohort index (cohort_seed = seed + 1009*index)')
ap.add_argument('--no-site-inputs', action='store_true', help='skip the (large) per-decision scheduling inputs; trajectories only')
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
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
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap
from run_phase4_portfolio_world_smoke import ACTORS

SITE = (0, 1, 2)
cfg = json.loads((X / 'configs/temporal/X_credit.json').read_text())
fp = source_fingerprint(X)
assert fp == '0a4f8f8c5ed684b62d72270b598de93425ec5e1210be8e94d36ee3feb4cba04e', fp
bootstrap(cfg['seed'], 'X')
dev = 'cuda:0'
actor = ACTORS['X']().to(dev)
saved = unpack(torch.load(SNAP, map_location='cpu', weights_only=False))
actor.load_state_dict(saved['learner']['modules']['actor']); actor.eval()
duals = WServiceDualController(); duals.load_state_dict(saved['duals'])
protocol = TemporalProtocol(**{**cfg['temporal'], 'active_cells': 21, 'users': 40})
rec_inputs = []
_act = TC.act_portfolio_world
cur = dict(t=None, cohort=None)


def act(**kw):
    t0 = time.perf_counter()
    step = _act(**kw)
    c = kw['serving_cell_index']
    if c in SITE and not a.no_site_inputs:
        rec_inputs.append(dict(cohort=cur['cohort'], tti=cur['t'], cell=c, wall_in_world_s=time.perf_counter() - t0,
                               kwargs={k: v for k, v in kw.items() if k not in ('actor', 'generator')},
                               generator_state=None,
                               decision=copy.deepcopy(step.physical_action.physical.decision),
                               conditional=step))
    return step


TC.act_portfolio_world = act
meta = dict(source_fingerprint=fp, snapshot=str(SNAP), site_cells=SITE, active_cells=21, users_per_cell=40, prbs=18, rbgs=18,
            slot_s=0.0005, protocol=dict(cfg['temporal'], active_cells=21, users=40), gpu=torch.cuda.get_device_name(0),
            label='REDUCED-BAND (18 PRB) trace; X-C snapshot actor loaded non-strictly; all 21 cells active as interferers',
            cohorts=[])
seed = cfg['seed']
for k in range(a.cohorts):
    index = a.start_index + k
    cohort_seed = seed + 1009 * index + 7919 * a.seed_offset
    cur['cohort'] = k
    world = TemporalWorld(protocol, layout_seed=seed, cohort_seed=cohort_seed, prices=duals.snapshot(), version=duals.version, device=dev)
    col = PortfolioPhysicalTrajectoryCollector('X'); frames = []; tti_wall = []
    with torch.no_grad():
        for t in range(protocol.total):
            cur['t'] = t
            frames.append(capture_public_frame(world.net.states))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            tr, decisions, snaps = world.policy_step('X', actor, greedy=False, record=True)
            torch.cuda.synchronize(); tti_wall.append(time.perf_counter() - t0)
            col.append(tr, actors=snaps)
        closed = [world.net.cells[c].world.closed for c in range(21)]
    traj = col.freeze()
    torch.save(dict(trajectory=traj, frames=tuple(frames), duals=duals.snapshot(), cohort_seed=cohort_seed), OUT / f'cohort{k}_trajectory.pt')
    meta['cohorts'].append(dict(index=index, cohort_seed=cohort_seed, physical_tti_wall_s=tti_wall,
                                site_offered_bytes=sum(closed[c].offered_bytes for c in SITE),
                                site_timely_bytes=sum(closed[c].timely_bytes for c in SITE),
                                all_offered_bytes=sum(x.offered_bytes for x in closed), all_timely_bytes=sum(x.timely_bytes for x in closed)))
    (OUT / 'capture_meta.json').write_text(json.dumps(meta, indent=1, default=str))
    print('cohort', k, 'mean physical TTI %.2f s' % (sum(tti_wall) / len(tti_wall)), json.dumps(meta['cohorts'][-1], default=str)[:300], flush=True)
for r in rec_inputs:
    r['conditional'] = None                     # step objects hold device tensors; inputs are what replay needs
if not a.no_site_inputs:
    torch.save(rec_inputs, OUT / 'site_inputs.pt')
(OUT / 'capture_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('site decisions recorded', len(rec_inputs))
