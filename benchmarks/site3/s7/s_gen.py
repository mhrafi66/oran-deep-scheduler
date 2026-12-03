#!/usr/bin/env python3
"""Stage 7S data generation (simulation side): a CLEAN three-cell S history for the measured update.
World: S d3b_r1 config with temporal 3 active cells x 40 UEs (other 18 cells silent), validated S tree. Learner state
(actor, world-Q twins + targets, prefix model, optimizers, RNG) from the R1 checkpoint, with its 2-cell replay and
prefix-contrast replay DISCARDED (fresh EpisodeReplay / empty prefix replay).
  history cohort 4 (branch cohort): run_world collection -> add_collection; compare_selected_slices (matched ADD/STOP
      branches, Sionna) -> add_pairs. NO learner update (history fill only).
  measured cohort 5 (not a branch cohort under prefix.every_cohorts=2): run_world -> add_collection.
Saves the learner state at the exact point run_cohort would call fit_teacher / update_world / fit_prefix, plus the
cohort-5 demonstrations and d1 record. Times: collection and branch generation separately (CUDA-synchronised)."""
import copy, json, os, sys, time
from pathlib import Path
H = Path.home(); TREE = H / 'ORAN_S_Training_Optimization'
for p in (TREE / 'scripts', TREE / 'src', TREE): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from oran_scheduler.rl.portfolio.s_d3.learner import D3PhysicalLearner
from oran_scheduler.rl.portfolio.s_d3.d1 import d1_at
from oran_scheduler.rl.portfolio.s_d3.evidence import D3PhysicalEvidence
from oran_scheduler.rl.portfolio.s_d3.slice_branches import compare_selected_slices
from oran_scheduler.rl.portfolio.s_d3.diagnostics import collection_stop_stats
from oran_scheduler.rl.portfolio.s_learnability.physical import run_world
from oran_scheduler.rl.portfolio.s_learnability.contract import configure
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import restore_rng, capture_rng
OUT = Path(sys.argv[1]); dev = 'cuda:0'
cfg = json.loads((TREE / 'configs/s_learnability/d3b_r1_pilot.json').read_text()); cfg['temporal'] = dict(cfg['temporal'], active_cells=3, users=40)
configure(dev, cfg['seed'], require_slurm=False)
L = D3PhysicalLearner(cfg, dev)
CK = H / 'oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt'
p = unpack(torch.load(CK, map_location='cpu', weights_only=True)); L.load_state_dict(p['learner']); restore_rng(p['rng'])
fresh = D3PhysicalLearner(cfg, dev); L.replay = fresh.replay; L.prefix_replay = []          # discard 2-cell history
protocol = TemporalProtocol(**cfg['temporal']); prices = torch.full((21, 43), float(cfg['prices']), dtype=torch.float64)
log = dict(checkpoint=str(CK), checkpoint_version=L.version, discarded_two_cell_history=True, cohorts=[])
for cohort in (4, 5):
    L.version = cohort; d1rec = d1_at(cfg['d1'], cohort); seed = cfg['train_seed_base'] + 1009 * (100 + cohort)
    torch.cuda.synchronize(); t = time.perf_counter()
    data = run_world(L.actor, L.prefix, protocol, prices, seed=seed, device=dev, mode='mixture', cohort=cohort, config=None,
                     guidance=d1rec['pf_probability'], record_behavior=True, keep=True, evidence_factory=D3PhysicalEvidence)
    torch.cuda.synchronize(); coll = time.perf_counter() - t
    rep = L.add_collection(data, cohort=cohort, seed=seed, prices=prices)
    row = dict(cohort=cohort, seed=seed, collection_sionna_s=coll, replay=rep, executed_stop=collection_stop_stats(data))
    if cohort % cfg['prefix']['every_cohorts'] == 0:
        torch.cuda.synchronize(); t = time.perf_counter()
        pairs, branch = compare_selected_slices(L, protocol, prices, data, seed=seed, device=dev, cohort=cohort)
        torch.cuda.synchronize(); row['branch_generation_s'] = time.perf_counter() - t
        L.add_pairs(pairs); L.physical_branch_ttis += branch['physical_steps']
        row['branch'] = {k: v for k, v in branch.items() if not isinstance(v, (list, dict))}; row['pairs'] = len(pairs)
    log['cohorts'].append(row)
    print(json.dumps(row, default=str), flush=True)
    if cohort == 5:
        demos = data['demos']
    del data
L.version = 5
torch.save(dict(learner=L.state_dict(), demos=demos, d1rec=d1_at(cfg['d1'], 5), prices=prices, rng=capture_rng(), log=log, cfg=cfg), OUT)
log['replay_transitions'] = len(L.replay) if hasattr(L.replay, '__len__') else None; log['prefix_pairs'] = len(L.prefix_replay)
(OUT.parent / (OUT.stem + '_log.json')).write_text(json.dumps(log, indent=1, default=str))
print('SAVED', OUT, json.dumps({k: log[k] for k in ('replay_transitions', 'prefix_pairs')}), flush=True)
