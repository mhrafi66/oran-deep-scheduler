#!/usr/bin/env python3
"""Export the 96 captured site-cell observations as PLAIN device-independent tensors (X tree, exactly as
act_portfolio_world prepares them: shortlist_with_required_retries -> from_phase4(...).to(cuda) -> x_public_aux_from_state
on the device). Every actor timer (reference X / optimized X / reference R / optimized R, each in its own process and source
tree) rebuilds RObservation / XPublicAux from this file, so paired measurements use identical inputs."""
import copyreg, json, sys, types
from dataclasses import fields
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.x_actor import x_public_aux_from_state
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
FX = Path(sys.argv[1]); OUT = Path(sys.argv[2]); dev = 'cuda:0'
meta = json.loads((FX / 'capture_meta.json').read_text())
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
seeds = {k: c['cohort_seed'] for k, c in enumerate(meta['cohorts'])}
rows = []
for r in inputs:
    kw = r['kwargs']; state = _tree_copy(kw['state'], dev)
    ids = shortlist_with_required_retries(state, tuple(int(u) for u in kw['shortlist']))
    obs = from_phase4(state.tensors, ids).to(dev)
    aux = x_public_aux_from_state(state=state, obs=obs, reported_rates=kw['x_rates'].to(dev), rate_source=kw['x_rate_source'],
                                  data_re_per_rbg=kw['x_data_re_per_rbg'])
    o = {f.name: (getattr(obs, f.name).cpu() if isinstance(getattr(obs, f.name), torch.Tensor) else getattr(obs, f.name)) for f in fields(obs)}
    a = {f.name: (getattr(aux, f.name).cpu() if isinstance(getattr(aux, f.name), torch.Tensor) else getattr(aux, f.name)) for f in fields(aux)}
    rows.append(dict(cohort=r['cohort'], tti=r['tti'], cell=r['cell'], cohort_seed=seeds[r['cohort']], obs=o, aux=a,
                     mandatory=tuple(int(x.ue_index) for x in state.retry_reservations),
                     recorded_allocation=r['decision'].allocation.candidate_by_user_slot.cpu()))
torch.save(rows, OUT)
print('observations', len(rows), 'aux source', rows[0]['aux']['source'])
