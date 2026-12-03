#!/usr/bin/env python3
"""Unit parity + timing of freeze_fast vs freeze_transmitter_from_report on the 78 captured busy-cell freeze calls."""
import copyreg, json, sys, time, types, os
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
TREE = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (TREE / 'scripts', TREE / 'src', TREE, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report as ref
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
import fast_grant as FG
dev = 'cuda:0'; FX = Path(sys.argv[1])
calls = torch.load(FX / 'freeze_calls.pt', map_location='cpu', weights_only=False)
def on(k, rep):
    k = dict(k); k['reported_csi'] = rep; k['allocation'] = _tree_copy(k['allocation'], dev); k['candidate_ues'] = k['candidate_ues'].to(dev); return k
full = [on(k, _tree_copy(k['reported_csi'], dev)) for k in calls]
site = [on(k, _tree_copy(replace(k['reported_csi'], **{f: getattr(k['reported_csi'], f)[:, :120] for f in FG._UE_FIELDS}), dev)) for k in calls]
res = dict(calls=len(calls), missing_edge_calls=sum(1 for k in calls if k['missing_edges']))
def nosync(**k):
    FG.NOSYNC = True
    try: return FG.freeze_fast(**k)
    finally: FG.NOSYNC = False
for name, fn, args in (('fast_full_report', FG.freeze_fast, full), ('fast_site_report', FG.freeze_fast, site), ('ref_site_report', ref, site), ('nosync_site_report', nosync, site)):
    eq = 0; diffs = []
    for a, b in zip(full, args):
        e, d, w = FG.plan_equal(ref(**a), fn(**b)); eq += e
        if not e: diffs.append((w, d))
    res[name] = dict(bitwise_equal=eq, differences=diffs[:5])
def bench(fn, args, reps=5):
    for k in args[:5]: fn(**k)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        for k in args: fn(**k)
    torch.cuda.synchronize(); return 1e3 * (time.perf_counter() - t) / (reps * len(args))
res['ms_per_busy_cell'] = dict(reference_full=bench(ref, full), reference_site=bench(ref, site), fast_full=bench(FG.freeze_fast, full), fast_site=bench(FG.freeze_fast, site), nosync_site=bench(nosync, site))
res['stats'] = dict(FG.STATS)
print(json.dumps(res, indent=1, default=str))
