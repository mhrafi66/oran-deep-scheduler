#!/usr/bin/env python3
"""Audit D: serving-side X-C sampled decisions depend only on the dedicated policy generator, not on global torch RNG
(which a shadow/adapting learner could consume). Same weights, same observations, global RNG scrambled between calls."""
import copyreg, json, sys, types, os, hashlib
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.phase6_r_actor import RObservation
from oran_scheduler.rl.portfolio.x_actor import XPublicAux
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import policy_generator
from run_phase4_portfolio_world_smoke import ACTORS
OBS, SNAP = sys.argv[1], sys.argv[2]; dev = 'cuda:0'
actor = ACTORS['X']().to(dev); actor.load_state_dict(unpack(torch.load(SNAP, map_location='cpu', weights_only=False))['learner']['modules']['actor']); actor.eval()
rows = torch.load(OBS, map_location='cpu', weights_only=False)
def run(scramble):
    out = []
    with torch.no_grad():
        for i, r in enumerate(rows):
            if scramble:
                torch.manual_seed(1000 + i); torch.cuda.manual_seed_all(7000 + i); torch.rand(97, device=dev); torch.randn(13)
            obs = RObservation(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in r['obs'].items()})
            aux = XPublicAux(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in r['aux'].items()})
            t = actor(obs, aux, greedy=False, generator=policy_generator(r['cohort_seed'], 'X', r['cell'], r['tti'], dev))
            out.append(hashlib.sha256(t.allocation.candidate_by_user_slot.cpu().numpy().tobytes() + t.actions.cpu().numpy().tobytes()).hexdigest()[:16])
    return out
a, b = run(False), run(True)
print(json.dumps(dict(observations=len(rows), sampled_decisions_identical_under_scrambled_global_rng=sum(x == y for x, y in zip(a, b)))))
