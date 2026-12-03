#!/usr/bin/env python3
"""Isolated three-cell compute benchmark, S (validated D3/R1 world-Q/MPO learner, ORAN_S_Training_Optimization tree,
recommended bitwise mode ORAN_S_CRITIC_IMPL=graph ORAN_S_NOGRAD_REUSE=1).
Config change only: temporal.active_cells 2 -> 3, temporal.users 12 -> 40 (d3b_r1_pilot.json). validate_d3_config is
called first (the D3 contract fixes 2 cells x 12 UEs); then the native per-cohort routine s_d3.cohort.run_cohort is
called directly with D3PhysicalLearner(config) restored strictly from the R1 checkpoint learner state (next cohort 4).
run_cohort's own timers split: collection (Sionna), teacher fit, matched-branch generation (Sionna), world update, prefix fit."""
import copy, json, os, sys, time
from pathlib import Path
H = Path.home(); TREE = H / 'ORAN_S_Training_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from oran_scheduler.rl.portfolio.s_d3.contract import validate_d3_config
from oran_scheduler.rl.portfolio.s_d3.learner import D3PhysicalLearner
from oran_scheduler.rl.portfolio.s_d3 import cohort as SC
from oran_scheduler.rl.portfolio.s_learnability.contract import configure
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import restore_rng
OUT = Path(sys.argv[1])
cfg = json.loads((TREE / 'configs/s_learnability/d3b_r1_pilot.json').read_text())
cfg['temporal'] = dict(cfg['temporal'], active_cells=3, users=40)
try:
    validate_d3_config(json.loads(json.dumps(cfg))); val = 'accepted'
except ValueError as e:
    val = f'REJECTED: {e}'
dev = 'cuda:0'
configure(dev, cfg['seed'], require_slurm=False)
learner = D3PhysicalLearner(cfg, dev)
CK = H / 'oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt'
p = unpack(torch.load(CK, map_location='cpu', weights_only=True))
try:
    learner.load_state_dict(p['learner']); load = f'learner state loaded (version {learner.version}, replay transitions from the 2-cell/12-UE pilot retained)'
except Exception as e:
    load = f'FAILED: {type(e).__name__}: {str(e)[:200]}'
restore_rng(p['rng'])
protocol = TemporalProtocol(**cfg['temporal'])
prices = torch.full((21, 43), float(cfg['prices']), dtype=torch.float64)
res = dict(label='isolated three-cell compute benchmark', arch='S', tree=str(TREE), env={k: v for k, v in os.environ.items() if k.startswith('ORAN_')},
           config_keys=dict(temporal_active_cells=3, users=40, prbs=18), validate_d3_config=val, checkpoint=str(CK), checkpoint_load=load,
           next_cohort=learner.version, branch_this_cohort=(learner.version % cfg['prefix']['every_cohorts'] == 0))
print(json.dumps(res), flush=True)
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
row, data = SC.run_cohort(learner, protocol, prices, cohort=learner.version, seed=cfg['train_seed_base'] + 1009 * 77, device=dev)
res['wall_s'] = time.time() - t0
res['timing'] = row['timing']; res['peak_gpu_MiB'] = torch.cuda.max_memory_allocated() / 2**20
tr = data.get('trajectory') if isinstance(data, dict) else None
res['effective_cells'] = dict(actor_cells=(sorted({c for r in tr.records for c in r.actors}) if tr is not None else None),
                              records=(sum(len(r.actors) for r in tr.records) if tr is not None else None), slots=(len(tr.records) if tr is not None else None))
res['branch'] = {k: v for k, v in (row.get('branch') or {}).items() if not isinstance(v, (list, dict))}
res['world_updates'] = row.get('world_updates'); res['prefix_updates'] = row.get('prefix_updates'); res['teacher'] = row.get('teacher')
res['replay'] = row.get('replay'); res['stats'] = row.get('stats')
OUT.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(dict(timing=res['timing'], effective_cells=res['effective_cells'], branch=res['branch'], peak=res['peak_gpu_MiB']), default=str), flush=True)
