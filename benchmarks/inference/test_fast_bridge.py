#!/usr/bin/env python3
"""Equivalence test: native bridge_r_action vs fast_bridge.bridge_r_action_fast on (a) every recorded C1 slot, unmodified,
and (b) deliberately corrupted actor allocations. Requires identical outcome: same exception type + message, or the same
decision (allocation values/dtype/shape/device, candidate ids). Uses the R reference actor to create genuine traces."""
import copy, copyreg, dataclasses, json, sys, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
TREE = Path.home() / 'ORAN_R_Inference_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE): sys.path.insert(0, str(p))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.simulator import phase6_r_phy_bridge as PB
from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.schedulers.allocation import CellAllocation
import fast_bridge as FB
dev = 'cuda:0'
FX = torch.load('/scratch/general/vast/u1472438/c1_fixtures/cell0_fixture.pt', map_location='cpu', weights_only=False)['rows']
raw = torch.load('/scratch/general/vast/u1472438/c1_fixtures/r_cohort_019.pt', map_location='cpu', weights_only=False)
actor = RRelationalActor().to(dev); actor.load_state_dict(raw['learner']['modules']['actor']); actor.eval()
NATIVE = PB.bridge_r_action
class Sentinel: pass


def outcome(fn, **kw):
    try:
        r = fn(**kw)
        al = r.decision.allocation.candidate_by_user_slot
        return ('ok', al.cpu().tolist(), str(al.dtype), tuple(al.shape), str(al.device), r.decision.queue_ue_by_candidate)
    except Exception as e:                       # noqa: BLE001 -- the outcome under test
        return ('raise', type(e).__name__, str(e))


def with_alloc(tr, alloc):
    """Consistent trace whose allocation/actions/decision all equal `alloc` (actions = alloc + 1)."""
    dec = dataclasses.replace(tr.decision, allocation=CellAllocation(alloc.clone()))
    return dataclasses.replace(tr, allocation=CellAllocation(alloc.clone()), actions=(alloc + 1).to(tr.actions.dtype), decision=dec)


cases = []; mism = []
with torch.inference_mode():
    for r in FX:
        state = _tree_copy(r['state'], dev)
        ids = PB.shortlist_with_required_retries(state, tuple(r['ids']))
        obs = from_phase4(state.tensors, ids).to(dev)
        tr = actor(obs, greedy=True)
        base = dict(state=state, observation=obs, local_to_global=r['mapping'], serving_cell_index=0, tx_power_w=r['power'],
                    noise_power_w=r['noise'], subcarriers_per_rbg=r['nominal_sc_per_rbg'], rbg_subcarrier_spans=r['sc_spans'],
                    reported_csi=Sentinel())
        variants = [('unmodified', tr)]
        a = tr.allocation.candidate_by_user_slot; K_ = len([u for u in obs.candidate_ids if u >= 0])
        rbg2 = obs.rbg[:, 2].cpu()
        if K_:
            for res in state.retry_reservations:                       # new data on a HARQ-reserved RBG
                x = a.clone(); x[0, res.rbgs[0]] = 0; variants.append(('harq_rbg_new_data', with_alloc(tr, x))); break
            un = [m for m in range(18) if float(rbg2[m]) <= .5 and not any(m in rr.rbgs for rr in state.retry_reservations)]
            if un: x = a.clone(); x[0, un[0]] = 0; variants.append(('unavailable_rbg', with_alloc(tr, x)))
            inel = [j for j in range(K_) if not bool(obs.eligible[j])]
            av = [m for m in range(18) if float(rbg2[m]) > .5]
            if inel and av: x = a.clone(); x[:, av[0]] = -1; x[0, av[0]] = inel[0]; variants.append(('ineligible_ue', with_alloc(tr, x)))
            if av: x = a.clone(); x[:, av[0]] = -1; x[0, av[0]] = 0; x[1, av[0]] = 0; variants.append(('duplicate_ue_same_rbg', with_alloc(tr, x)))
            x = a.clone(); x[0, 0] = (int(x[0, 0]) + 1) if int(x[0, 0]) < K_ - 1 else -1
            bad = dataclasses.replace(tr, allocation=CellAllocation(x)); variants.append(('trace_allocation_mismatch', bad))
        for name, t in variants:
            n = outcome(NATIVE, trace=t, **base); f = outcome(FB.bridge_r_action_fast, trace=t, **base)
            if n[0] == 'raise' and n[1] == 'TypeError' and 'Published CSI must be' in n[2]:
                n = ('busy-valid',) ; f = ('busy-valid',) if f[0] == 'raise' and 'Published CSI must be' in f[2] else f
            cases.append(dict(slot=(r['seed'], r['tti']), case=name, native=n[:3] if n[0] == 'raise' else n[0], same=(n == f)))
            if n != f: mism.append(dict(slot=(r['seed'], r['tti']), case=name, native=str(n)[:300], fast=str(f)[:300]))
summary = dict(total=len(cases), identical=sum(c['same'] for c in cases), mismatches=mism[:5],
               by_case={k: [sum(1 for c in cases if c['case'] == k), sum(1 for c in cases if c['case'] == k and c['same'])]
                        for k in sorted({c['case'] for c in cases})})
Path(sys.argv[1]).write_text(json.dumps(dict(summary=summary, cases=cases), indent=1, default=str)); print(json.dumps(summary, default=str))
