#!/usr/bin/env python3
"""Where does one cell's grant time go? cProfile of act_portfolio_world on the captured site inputs (X-C actor)."""
import copyreg, cProfile, pstats, io, os, sys, time, types, json
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch; torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import world_policy as WP
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import policy_generator
from run_phase4_portfolio_world_smoke import ACTORS
FX = Path(sys.argv[1]); dev = 'cuda:0'
meta = json.loads((FX / 'capture_meta.json').read_text()); inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
seeds = {k: c['cohort_seed'] for k, c in enumerate(meta['cohorts'])}
actor = ACTORS['X']().to(dev); actor.load_state_dict(unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))['learner']['modules']['actor']); actor.eval()
T = {}
def timed(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try: return fn(*x, **k)
        finally: torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
import oran_scheduler.simulator.phase4_causal_phy as CP
for mod in (WP, CP):
    if hasattr(mod, 'freeze_transmitter_from_report'): timed(mod, 'freeze_transmitter_from_report', 'freeze_transmitter_from_report (MU-MIMO precoder/MCS = grant)')
timed(type(actor), 'forward', 'X actor forward (goal/bundle/residual rollout)')
def run(r):
    kw = dict(r['kwargs']); kw.pop('greedy', None)
    torch.cuda.synchronize(); t = time.perf_counter()
    kw['state'] = _tree_copy(kw['state'], dev); kw['reported_csi'] = _tree_copy(kw['reported_csi'], dev)
    if kw.get('x_rates') is not None: kw['x_rates'] = kw['x_rates'].to(dev)
    torch.cuda.synchronize(); T['host->device transfer'] = T.get('host->device transfer', 0.) + time.perf_counter() - t
    WP.act_portfolio_world(actor=actor, greedy=False, generator=policy_generator(seeds[r['cohort']], 'X', r['cell'], r['tti'], dev), **kw)
with torch.no_grad():
    for r in inputs[:6]: run(r)
    T.clear(); t0 = time.perf_counter()
    for r in inputs[6:36]: run(r)
    total = time.perf_counter() - t0
    pr = cProfile.Profile(); pr.enable()
    for r in inputs[36:42]: run(r)
    pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(12)
out = dict(cells=30, total_s=total, per_cell_ms=1e3 * total / 30, components_s=T, components_share={k: v / total for k, v in T.items()})
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + '\n\n' + s.getvalue())
print(json.dumps(out, indent=1)); print(s.getvalue()[:2500])
