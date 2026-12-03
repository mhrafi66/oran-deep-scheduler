#!/usr/bin/env python3
"""Mode A for the other architectures: ONE three-cell site's grant path on the SAME captured site inputs.

Each architecture runs in its own process against its own source tree (fingerprint recorded):
  R, T, W : ~/ORAN_RWT_Teacher_Optimization (teacher-optimized RWT tree; long-run checkpoints r/cohort_001, t/cohort_013,
            w/cohort_012)
  X-A     : the frozen X tree, 12-cohort pilot snapshot ref_b0 actor
The captured local cell states / published reports come from the X-C behaviour trace (same physical world); for R/T/W
the trace is therefore an observation-replay fixture (inputs are valid local observations; actions are not those
architectures' own behaviour). Timing boundary as mode A: host inputs -> 3 cells' act_portfolio_world -> grants on host.
"""
import argparse, copyreg, json, os, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser(); ap.add_argument('--arch', required=True, choices=['R', 'T', 'W', 'X-A', 'S'])
ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True); ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--greedy', action='store_true')
a = ap.parse_args()
HOME = Path.home()
TREE = HOME / {'X-A': 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated', 'S': 'ORAN_S_Training_Optimization'}.get(a.arch, 'ORAN_RWT_Teacher_Optimization')
for p in (TREE / 'scripts', TREE / 'src', TREE):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.world_policy import act_portfolio_world
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.utils.physical_rng import policy_generator
import oran_scheduler
dev = 'cuda:0'
FX = Path(a.fixture)
meta = json.loads((FX / 'capture_meta.json').read_text())
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
seeds = {k: c['cohort_seed'] for k, c in enumerate(meta['cohorts'])}
arch = 'X' if a.arch == 'X-A' else a.arch
if a.arch == 'S':
    from oran_scheduler.rl.portfolio.s_d3.learner import D3PhysicalLearner
    from oran_scheduler.rl.portfolio.s_learnability.contract import configure
    scfg = json.loads((TREE / 'configs/s_learnability/d3b_r1_pilot.json').read_text())
    configure(dev, scfg['seed'], require_slurm=False)
    ck = HOME / 'oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt'
    sl = D3PhysicalLearner(scfg, dev)
    sl.actor.load_state_dict(unpack(torch.load(ck, map_location='cpu', weights_only=True))['learner']['actor'])
    actor = sl.actor
elif a.arch == 'X-A':
    from run_phase4_portfolio_world_smoke import ACTORS
    actor = ACTORS['X']().to(dev)
    ck = HOME / 'oran-x-credit-gpu-pilot/pilot-20261123T180844Z/snapshot_12cohort/train/ref_b0/checkpoint.pt'
    actor.load_state_dict(unpack(torch.load(ck, map_location='cpu', weights_only=False))['learner']['modules']['actor'])
else:
    from oran_scheduler.rl.portfolio.rwt.runtime import make_actor
    CK = HOME / 'oran-rwt-long-15cells-20261119T211737Z'
    ck = {'R': CK / 'r/segment-0/cohort_001.pt', 'T': CK / 't/segment-2/cohort_013.pt', 'W': CK / 'w/segment-1/cohort_012.pt'}[a.arch]
    p = torch.load(ck, map_location='cpu', weights_only=True); p = unpack(p) if 'learner' not in p else p
    actor = make_actor(a.arch, dev); actor.load_state_dict(p['learner']['modules']['actor'], strict=True)
actor.eval()
slots = {}
for r in inputs:
    slots.setdefault((r['cohort'], r['tti']), []).append(r)
slots = [sorted(slots[k], key=lambda z: z['cell']) for k in sorted(slots)]


def cell(r):
    kw = dict(r['kwargs']); kw.pop('greedy', None); kw.pop('generator', None)
    kw['state'] = _tree_copy(kw['state'], dev); kw['reported_csi'] = _tree_copy(kw['reported_csi'], dev)
    if arch != 'X':
        for k in ('x_rates', 'x_rate_source', 'x_data_re_per_rbg'):
            kw.pop(k, None)
    elif kw.get('x_rates') is not None:
        kw['x_rates'] = kw['x_rates'].to(dev)
    if arch == 'T':
        kw['shortlist'] = ()
    step = act_portfolio_world(architecture=arch, actor=actor, greedy=a.greedy,
                               generator=policy_generator(seeds[r['cohort']], arch, r['cell'], r['tti'], dev),
                               **{k: v for k, v in kw.items() if k != 'architecture'})
    d = step.physical_action.physical.decision
    alloc = d.allocation.candidate_by_user_slot.cpu()
    return int((alloc >= 0).sum())


res = dict(arch=a.arch, tree=str(TREE), tree_fingerprint=source_fingerprint(TREE), import_path=oran_scheduler.__file__, checkpoint=str(ck),
           greedy=a.greedy, per_cell_ms=[], site_ms=[], assignments=[], gpu=torch.cuda.get_device_name(0),
           label='observation replay of the X-C behaviour trace (valid local inputs; not this architecture\'s own behaviour)')
with torch.no_grad():
    for rep in range(a.reps):
        for slot in slots:
            torch.cuda.synchronize(); ts = time.perf_counter()
            for r in slot:
                t0 = time.perf_counter(); n = cell(r); res['per_cell_ms'].append(1e3 * (time.perf_counter() - t0))
                if rep == 0: res['assignments'].append(n)
            res['site_ms'].append(1e3 * (time.perf_counter() - ts))
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
warm = res['site_ms'][len(slots):]
res['summary'] = dict(site_ms_p50=q(warm, .5), site_ms_p95=q(warm, .95), site_ms_p99=q(warm, .99), site_ms_max=max(warm),
                      per_cell_ms_p50=q(res['per_cell_ms'], .5), slots_timed=len(warm), peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
                      cells_with_service=sum(1 for n in res['assignments'] if n > 0), cell_decisions=len(res['assignments']))
Path(a.out).write_text(json.dumps(res, indent=1))
print(a.arch, json.dumps(res['summary']))
