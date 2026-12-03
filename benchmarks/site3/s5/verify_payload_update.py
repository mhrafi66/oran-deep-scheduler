#!/usr/bin/env python3
"""Reproduce validated X-C updates from the minimal payload alone (no full_public, no frames, remote rows zero)."""
import copy, copyreg, hashlib, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X, Path(__file__).resolve().parent): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
from run_phase4_portfolio_world_smoke import ACTORS
import telemetry_payload as TP
cfgname, P, template, snapshot = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
idx = [12, 13] if cfgname == 'window' else [12, 13, 14, 15]
cfg = json.loads((X / 'configs/temporal/X_credit.json').read_text())
cs = json.loads(json.dumps(cfg)); cs['temporal']['active_cells'] = 3; cs['active_cells'] = 3
if cfgname == 'block': cs['x_credit'] = dict(cs['x_credit'], baseline='block_loo', block_cohorts=4)
saved = unpack(torch.load(snapshot, map_location='cpu', weights_only=False))
bootstrap(cfg['seed'], 'X')
actor = ACTORS['X']().to('cuda:0'); learner = IndependentLearner('X', actor, cs)
actor.load_state_dict(saved['learner']['modules']['actor']); learner.optimizers['actor'].load_state_dict(copy.deepcopy(saved['learner']['optimizers']['actor']))
learner.world_ttis = saved['learner']['world_ttis']; learner.version = saved['learner']['version']
if 'rng' in saved: restore_rng(saved['rng'])
tmpl = torch.load(template, map_location='cpu', weights_only=False)['trajectory']
rows = []
for i in idx:
    t = time.perf_counter(); pl = torch.load(P / f'payload_cohort{i}.pt', weights_only=False); tr, duals = TP.from_payload(pl, tmpl); de = time.perf_counter() - t
    assert all(s.full_public is None for r in tr.records for s in r.actors.values())
    torch.cuda.synchronize(); t0 = time.perf_counter()
    upd = learner.update(tr, (None,) * len(tr.records), duals, cohort_seed=0)
    torch.cuda.synchronize(); rows.append(dict(cohort=i, deserialize_s=de, update_s=time.perf_counter() - t0, accepted=[r.get('accepted') for r in (upd.get('actor') or []) if isinstance(r, dict)]))
sha = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in learner.actor.state_dict().values())).hexdigest()
expected = {'window': 'e59a1cc5b1ae9e566ec7850ff935b17a35ee0da3b6405d00a0cdf3dbaba4431d', 'block': '37375b221f36'}[cfgname]
print(json.dumps(dict(config=cfgname, rows=rows, actor_sha256=sha, matches_validated=sha.startswith(expected))))
