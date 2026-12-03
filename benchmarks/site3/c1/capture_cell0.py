#!/usr/bin/env python3
"""One-cell inference fixture (Stage C1): records, for ONE serving cell (default site 0 / cell 0), every input the native
one-cell entry point act_portfolio_world needs, at every TTI of a full 21-active-cell world (40 UEs/cell, 18 PRB/RBG,
0.5 ms). Behaviour on all 21 cells: the neutral reported SU-PF scheduler (world policy_step('PF')), so no trained actor
shapes the recorded queues/HARQ. Scenarios: the campaign development seeds (layout = cohort = seed,
channel_seed = event_seed(seed,'rwt-fading'), prices 0.1) -- identical to the Campaign21 matched evaluation.
Recorded per TTI (CPU copies, outside any timer): the cell's Phase4WorldState, its own 40x18 published rates, the SU-PF
shortlist ids and the PF history inputs that rank them, the local->global UE map, and (for optional grant timing only)
the network-wide published report object + radio constants."""
import argparse, copy, copyreg, json, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cell', type=int, default=0)
ap.add_argument('--seeds', type=int, nargs='+', default=[28111907, 28112916]); a = ap.parse_args()
SRC = Path.home() / 'ORAN_Campaign21_20261129/src_x'
for p in (SRC / 'scripts', SRC / 'src', SRC): sys.path.insert(0, str(p))
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.event_rng import event_seed
cfg = json.loads((SRC / 'configs/campaign21/X_C_21cells_40ue_18prb.json').read_text())
protocol = TemporalProtocol(**cfg['temporal']); assert protocol.active_cells == 21 and protocol.users == 40 and protocol.prbs == 18
dev = 'cuda:0'; rows = []; C = a.cell
meta = dict(source=str(SRC), source_sha256=source_fingerprint(SRC), cell=C, site=C // 3, active_cells=21, users=40, rbgs=18,
            behaviour='reported SU-PF on all 21 cells', seeds=a.seeds, gpu=torch.cuda.get_device_name(0), cohorts=[])
for seed in a.seeds:
    world = TemporalWorld(protocol, layout_seed=seed, cohort_seed=seed, prices=torch.full((21, 43), .1, dtype=torch.float64),
                          version=0, device=dev, channel_seed=event_seed(seed, 'rwt-fading') % (2**31 - 1))
    _pi = world.policy_inputs
    def policy_inputs(c, _pi=_pi, world=world, seed=seed):
        state, rates, ids = _pi(c)
        if c == C:
            hist = world.pf[c]; r = world.radio
            rows.append(dict(seed=seed, tti=int(state.tti_index), cell=c, state=_tree_copy(state, 'cpu'), rates=rates.detach().cpu().clone(),
                             ids=tuple(int(u) for u in ids), pf_averages=copy.deepcopy(list(hist.averages)), pf_floor=float(hist.floor),
                             mapping=dict(world.net.cells[c].global_ue_by_local),
                             report=_tree_copy(r.report, 'cpu'), power=float(r.power), noise=float(r.noise),
                             nominal_sc_per_rbg=int(r.geometry.nominal_sc_per_rbg), sc_spans=tuple(tuple(s) for s in r.geometry.sc_spans)))
        return state, rates, ids
    world.policy_inputs = policy_inputs
    t0 = time.perf_counter()
    with torch.no_grad():
        for t in range(protocol.total):
            world.policy_step('PF', None, greedy=True, record=False)
    meta['cohorts'].append(dict(seed=seed, ttis=protocol.total, wall_s=time.perf_counter() - t0))
    print('seed', seed, 'done', time.perf_counter() - t0, flush=True)
torch.save(dict(meta=meta, rows=rows), a.out)
print(json.dumps(dict(rows=len(rows), meta=meta), default=str))
