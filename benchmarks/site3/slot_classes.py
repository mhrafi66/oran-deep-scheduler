#!/usr/bin/env python3
"""Classify the captured site cell-slots and count X residual ADD/STOP on ELIGIBLE residual bands.

Per (cohort, TTI, site cell):
  busy             : the grant assigns >= 1 RBG
  structural       : no RBG assigned AND no legal ADD existed anywhere (no eligible UE/edge/open band) -> nothing to decide
  stop             : no RBG assigned although >= 1 legal ADD existed (the policy chose STOP)
Residual stage (X trace actions [18 bands, 8 steps], legal masks [8 steps, 18, C+1]): a (band, step) is ELIGIBLE when some
ADD is legal there; on eligible (band, step) pairs we count ADD (action > 0) and STOP (action == 0).
"""
import copyreg, json, sys, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
import torch
FX = Path(sys.argv[1]); OUT = Path(sys.argv[2])
cells = []; add = stop = elig = 0; goal_stop = goal_add = 0
for k in (0, 1):
    d = torch.load(FX / f'cohort{k}_trajectory.pt', map_location='cpu', weights_only=False)
    for r in d['trajectory'].records:
        for c, s in r.actors.items():
            if c not in (0, 1, 2):
                continue
            t = s.native_trace
            alloc = t.allocation.candidate_by_user_slot
            res_a = t.actions; res_l = t.legal_masks
            if tuple(res_a.shape) == (18, 8):
                res_a = res_a.T
            if res_l.shape[0] != 8:
                res_l = res_l.permute(1, 0, 2)
            e = res_l[..., 1:].any(-1)                        # [8, 18]
            elig += int(e.sum()); add += int((e & (res_a > 0)).sum()); stop += int((e & (res_a == 0)).sum())
            gm = t.goal_masks; ga = t.goal_actions
            ge = gm[:, 1:].any(-1)
            goal_add += int((ge & (ga > 0)).sum()); goal_stop += int((ge & (ga == 0)).sum())
            served = bool((alloc >= 0).any()); any_legal = bool(e.any()) or bool(ge.any())
            cells.append(dict(cohort=k, tti=r.tti if hasattr(r, 'tti') else None, cell=c,
                              cls='busy' if served else ('stop' if any_legal else 'structural'),
                              rbgs=int((alloc >= 0).any(0).sum()) if alloc.ndim == 2 else int((alloc >= 0).sum()),
                              forced_retry_ues=len(s.forced_retry_ues)))
cnt = {x: sum(1 for z in cells if z['cls'] == x) for x in ('busy', 'structural', 'stop')}
res = dict(cell_slots=len(cells), classes=cnt, residual_eligible_band_steps=elig, residual_add=add, residual_stop=stop,
           goal_eligible_add=goal_add, goal_eligible_stop=goal_stop, shapes=dict(actions=list(t.actions.shape), legal=list(t.legal_masks.shape)), cells=cells)
OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != 'cells'}))
