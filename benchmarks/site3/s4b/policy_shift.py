#!/usr/bin/env python3
"""How far did the activated site-0 update move the X-C policy? v0 vs v1 on the 96 Stage-3f site observations."""
import copyreg, json, sys, types, os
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
OBS, RES, SNAP = sys.argv[1], sys.argv[2], sys.argv[3]
dev = 'cuda:0'
v0 = ACTORS['X']().to(dev); v0.load_state_dict(unpack(torch.load(SNAP, map_location='cpu', weights_only=False))['learner']['modules']['actor']); v0.eval()
v1 = ACTORS['X']().to(dev); v1.load_state_dict(torch.load(RES, map_location='cpu', weights_only=False)['site_actor']); v1.eval()
rows = torch.load(OBS, map_location='cpu', weights_only=False)
out = dict(observations=len(rows), greedy_alloc_differs=0, sampled_alloc_differs=0, max_abs_logp_diff=0., mean_abs_logp_diff=0.)
diffs = []
with torch.no_grad():
    for r in rows:
        obs = RObservation(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in r['obs'].items()})
        aux = XPublicAux(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in r['aux'].items()})
        g0, g1 = v0(obs, aux, greedy=True), v1(obs, aux, greedy=True)
        out['greedy_alloc_differs'] += int(not torch.equal(g0.allocation.candidate_by_user_slot, g1.allocation.candidate_by_user_slot))
        s0 = v0(obs, aux, greedy=False, generator=policy_generator(r['cohort_seed'], 'X', r['cell'], r['tti'], dev))
        s1 = v1(obs, aux, greedy=False, generator=policy_generator(r['cohort_seed'], 'X', r['cell'], r['tti'], dev))
        out['sampled_alloc_differs'] += int(not torch.equal(s0.allocation.candidate_by_user_slot, s1.allocation.candidate_by_user_slot))
        # same actions under both weights: log-prob of v0's sampled trace under v1 via teacher forcing
        t1 = v1.rollout(obs, aux, goal_actions=s0.goal_actions, bundle_actions=s0.bundle_actions, residual_actions=s0.actions.reshape(8, 18) if s0.actions.numel() == 144 else None)
        d = (t1.component_logps - s0.component_logps).abs()
        diffs.append(float(d.max()))
out['max_abs_logp_diff'] = max(diffs); out['mean_abs_logp_diff'] = sum(diffs) / len(diffs)
print(json.dumps(out))
