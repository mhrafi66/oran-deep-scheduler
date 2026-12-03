#!/usr/bin/env python3
"""Stage 4a: profile freeze_transmitter_from_report on the 96 captured site cells (X-C greedy graph actor path)."""
import copyreg, cProfile, importlib.util, io, json, os, pstats, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
H = Path.home(); TREE = H / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (TREE / 'scripts', TREE / 'src', TREE): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio import physical_bridge as PB
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor, x_public_aux_from_state
from oran_scheduler.simulator import phase6_r_phy_bridge as RB
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
dev = torch.device('cuda:0'); FX = Path(sys.argv[1])
meta = json.loads((FX / 'capture_meta.json').read_text())
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
actor = XCompletionBundleActor().to(dev); actor.load_state_dict(unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))['learner']['modules']['actor']); actor.eval()
rep = inputs[0]['kwargs']['reported_csi']
for f in ('csi_snapshot', 'effective_channels', 'recommended_rank'):
    x = getattr(rep, f); print(f, tuple(x.shape), x.dtype, round(x.numel() * x.element_size() / 2**20, 2), 'MiB')
print('report fields', [k for k in rep.__dataclass_fields__])
calls = []
_f = RB.freeze_transmitter_from_report
def cap(*a, **k):
    calls.append(k); return _f(*a, **k)
RB.freeze_transmitter_from_report = cap
with torch.no_grad():
    for r in inputs:
        kw = r['kwargs']; state = _tree_copy(kw['state'], dev); report = _tree_copy(kw['reported_csi'], dev)
        ids = shortlist_with_required_retries(state, tuple(int(u) for u in kw['shortlist']))
        obs = from_phase4(state.tensors, ids).to(dev)
        aux = x_public_aux_from_state(state=state, obs=obs, reported_rates=kw['x_rates'].to(dev), rate_source=kw['x_rate_source'], data_re_per_rbg=kw['x_data_re_per_rbg'])
        tr = actor(obs, aux, greedy=True)
        PB.bridge_portfolio_action(architecture='X', state=state, observation=obs, trace=tr, reported_csi=report, local_to_global=kw['local_to_global'],
            serving_cell_index=kw['serving_cell_index'], tx_power_w=kw['tx_power_w'], noise_power_w=kw['noise_power_w'],
            subcarriers_per_rbg=kw['subcarriers_per_rbg'], rbg_subcarrier_spans=kw['rbg_subcarrier_spans'])
RB.freeze_transmitter_from_report = _f
print('freeze calls', len(calls), 'bands per call', sorted(int((k['allocation'].candidate_by_user_slot >= 0).any(0).sum()) for k in calls)[::8])
torch.cuda.synchronize(); t = time.perf_counter()
for k in calls: _f(**k)
torch.cuda.synchronize(); print('freeze total %.1f ms per call' % (1e3 * (time.perf_counter() - t) / len(calls)))
pr = cProfile.Profile(); pr.enable()
for k in calls: _f(**k)
torch.cuda.synchronize(); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(18); print(s.getvalue()[:5000])
torch.save(calls, FX / 'freeze_calls.pt')
