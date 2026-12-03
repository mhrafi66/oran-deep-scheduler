#!/usr/bin/env python3
"""Share of the 16-slot X-C update spent in no-grad replays vs differentiable replay+backward (original sequential)."""
import copyreg, json, sys, time, types, os
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.prefix_training import replay_components
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from run_phase4_portfolio_world_smoke import ACTORS
FX = Path(sys.argv[1]); meta = json.loads((FX / 'capture_meta.json').read_text())
actor = ACTORS['X']().cuda(); actor.load_state_dict(unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))['learner']['modules']['actor'])
tr = torch.load(FX / 'cohort1_trajectory.pt', map_location='cpu', weights_only=False)['trajectory']
snaps = [s for r in tr.records for c, s in sorted(r.actors.items()) if c < 3]
def t_nograd():
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.no_grad():
        for s in snaps: replay_components(actor, s)
    torch.cuda.synchronize(); return time.perf_counter() - t
def t_grad():
    torch.cuda.synchronize(); t = time.perf_counter()
    for s in snaps:
        n, e = replay_components(actor, s); (n.sum() + e.sum()).backward()
    torch.cuda.synchronize(); actor.zero_grad(set_to_none=True); return time.perf_counter() - t
t_nograd(); t_grad()
ng = sorted(t_nograd() for _ in range(3))[1]; gr = sorted(t_grad() for _ in range(3))[1]
# original mandatory PPO: 1 behaviour pass + 2 x (grad pass + post-epoch no-grad pass); diagnostic: 1 grad pass (autograd.grad)
print(json.dumps(dict(records=len(snaps), nograd_pass_s=ng, grad_pass_s=gr, mandatory_estimate_s=3 * ng + 2 * gr,
                      nograd_share_of_mandatory=3 * ng / (3 * ng + 2 * gr))))
