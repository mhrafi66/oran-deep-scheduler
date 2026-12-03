#!/usr/bin/env python3
"""Mode A -- scheduling alone for ONE three-cell site (trace replay of the captured site inputs).

Timing boundary per slot (site TTI): local observations available in HOST memory -> for each of the 3 site cells:
host->device transfer of the cell's local state + published report, act_portfolio_world (actor, legality/HARQ retry
reservation, MU-MIMO transmitter freeze = grant construction), grant copied back to host (allocation matrix + MCS).
Reports per-cell latency and time until the LAST of the three grants is ready. Decisions are verified against the
recorded behaviour decisions (same per-(cohort seed, arch, cell, TTI) sampling generator).
--policy pf: the locally implementable reported SU-PF baseline on the same grant path (fresh local PF history:
timing-comparable, decision values not comparable to a warmed history -- labelled).
"""
import argparse, copyreg, json, os, statistics, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
ap = argparse.ArgumentParser(); ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--policy', default='x-c-sampled', choices=['x-c-sampled', 'x-c-greedy', 'pf']); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--perturb-remote', action='store_true'); ap.add_argument('--share-report', action='store_true', help='transfer the published report once per slot, shared by the 3 cells (exact)')
a = ap.parse_args()
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from dataclasses import replace
from oran_scheduler.rl.portfolio.world_policy import act_portfolio_world
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import policy_generator
from run_phase4_portfolio_world_smoke import ACTORS

FX = Path(a.fixture); dev = 'cuda:0'
meta = json.loads((FX / 'capture_meta.json').read_text())
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
seeds = {k: c['cohort_seed'] for k, c in enumerate(meta['cohorts'])}
actor = ACTORS['X']().to(dev)
saved = unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))
actor.load_state_dict(saved['learner']['modules']['actor']); actor.eval()
slots = {}
for r in inputs:
    slots.setdefault((r['cohort'], r['tti']), []).append(r)
slots = [slots[k] for k in sorted(slots)]


def pf_cell(r):
    from oran_scheduler.rl.phase6_r_reported_pf import PublicACKPFHistory, reported_su_pf_allocation
    from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
    from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
    from oran_scheduler.schedulers.allocation import CellAllocation
    kw = r['kwargs']; state = _tree_copy(kw['state'], dev); report = _tree_copy(kw['reported_csi'], dev)
    users = state.tensors.eligible.shape[0]
    ids = list(kw['shortlist'])
    shortlist = shortlist_with_required_retries(state, ids)
    allowed = torch.zeros(users, dtype=torch.bool, device=dev)
    if shortlist: allowed[list(shortlist)] = True
    rates = kw['x_rates'].to(dev)[:users] if kw.get('x_rates') is not None else torch.ones(users, 18, device=dev)
    hist = pf_cell.hist.setdefault(r['cell'], PublicACKPFHistory(users))
    physical = reported_su_pf_allocation(public=state.packets, eligible=allowed & state.tensors.eligible[:users].to(dev),
                                         reported_scores=rates, history=hist, retry_reservations=state.retry_reservations)
    positions = torch.full((users + 1,), -1, dtype=torch.long, device=dev)
    for j, u in enumerate(shortlist): positions[u] = j
    matrix = positions[physical]
    mapping = kw['local_to_global']
    if bool((matrix >= 0).any()):
        rank = report.recommended_rank.clone()
        for res in state.retry_reservations:
            rank[0, mapping[res.ue_index]] = res.num_layers
        missing = frozenset((mapping[int(u)], band) for band in range(18) for u in physical[:, band].tolist()
                            if u >= 0 and not state.tensors.edge_valid[u, band])
        tx = freeze_transmitter_from_report(allocation=CellAllocation(matrix), candidate_ues=torch.tensor([mapping[u] for u in shortlist], device=dev),
                                            reported_csi=replace(report, recommended_rank=rank), report_tti=state.tensors.report_tti,
                                            decision_tti=r['tti'], subcarriers_per_rbg=kw['subcarriers_per_rbg'],
                                            rbg_subcarrier_spans=kw['rbg_subcarrier_spans'], serving_cell_index=r['cell'],
                                            tx_power_w=kw['tx_power_w'], noise_power_w=kw['noise_power_w'], missing_edges=missing)
    return matrix.cpu()


pf_cell.hist = {}



SITE_UES = sorted({int(g) for r in inputs for g in r['kwargs']['local_to_global'].values()})


def perturb_remote(report):
    """BOUNDARY TEST: randomise every published-report row that belongs to a UE outside the site's three cells."""
    gen = torch.Generator().manual_seed(99)
    out = {}
    for f in ('csi_snapshot', 'effective_channels', 'recommended_rank'):
        x = getattr(report, f, None)
        if not isinstance(x, torch.Tensor) or x.ndim < 2:
            continue
        y = x.clone(); remote = torch.ones(y.shape[1], dtype=torch.bool); remote[SITE_UES] = False
        if y.is_complex():
            noise = torch.randn(y[:, remote].shape, generator=gen, dtype=torch.float32)
            y[:, remote] = (noise + 1j * noise.flip(-1)).to(y.dtype)
        elif y.is_floating_point():
            y[:, remote] = torch.rand(y[:, remote].shape, generator=gen, dtype=y.dtype)
        else:
            y[:, remote] = torch.randint(1, 3, y[:, remote].shape, generator=gen, dtype=y.dtype)
        out[f] = y
    return replace(report, **out)


def x_cell(r, greedy):
    """(x_cell.shared: per-slot device copy of the published report when --share-report)"""
    kw = dict(r['kwargs']); kw.pop('greedy', None); kw.pop('generator', None)
    if a.perturb_remote:
        kw['reported_csi'] = perturb_remote(kw['reported_csi'])
    kw['state'] = _tree_copy(kw['state'], dev)
    kw['reported_csi'] = x_cell.shared if (a.share_report and x_cell.shared is not None) else _tree_copy(kw['reported_csi'], dev)
    for k in ('x_rates',):
        if kw.get(k) is not None: kw[k] = kw[k].to(dev)
    step = act_portfolio_world(actor=actor, greedy=greedy, generator=policy_generator(seeds[r['cohort']], 'X', r['cell'], r['tti'], dev), **kw)
    d = step.physical_action.physical.decision
    return d.allocation.candidate_by_user_slot.cpu(), d


x_cell.shared = None
res = dict(share_report=a.share_report, perturb_remote=a.perturb_remote, policy=a.policy, fixture=str(FX), slots=len(slots), cells_per_slot=3, per_cell_ms=[], site_ms=[], decisions_match=[],
           hardware=dict(gpu=torch.cuda.get_device_name(0), cpus_allocated=4, note='single CUDA stream, one Python process'))
with torch.no_grad():
    for rep in range(a.reps):
        for slot in slots:
            torch.cuda.synchronize(); t_slot = time.perf_counter()
            x_cell.shared = _tree_copy(slot[0]['kwargs']['reported_csi'], dev) if a.share_report else None
            for r in sorted(slot, key=lambda z: z['cell']):
                t0 = time.perf_counter()
                if a.policy == 'pf':
                    try:
                        pf_cell(r)
                    except ValueError as e:              # X-C MU HARQ retries are not representable by single-user PF
                        res.setdefault('pf_incompatible', []).append(dict(cohort=r['cohort'], tti=r['tti'], cell=r['cell'], error=str(e)))
                else:
                    alloc, d = x_cell(r, greedy=a.policy == 'x-c-greedy')
                    if rep == 0 and a.policy == 'x-c-sampled':
                        res['decisions_match'].append(bool(torch.equal(alloc, r['decision'].allocation.candidate_by_user_slot.cpu())))
                res['per_cell_ms'].append(1e3 * (time.perf_counter() - t0))
            res['site_ms'].append(1e3 * (time.perf_counter() - t_slot))
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
warm = res['site_ms'][len(slots):] if a.reps > 1 else res['site_ms']           # drop the first (warm-up) pass
res['summary'] = dict(site_ms_p50=q(warm, .5), site_ms_p95=q(warm, .95), site_ms_p99=q(warm, .99), site_ms_max=max(warm),
                      per_cell_ms_p50=q(res['per_cell_ms'], .5), per_cell_ms_p99=q(res['per_cell_ms'], .99),
                      slots_timed=len(warm), decisions_match=(all(res['decisions_match']) if res['decisions_match'] else None),
                      decisions_checked=len(res['decisions_match']), peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
                      slot_budget_ms=0.5, provisional_target_ms=0.1)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res['summary']))

