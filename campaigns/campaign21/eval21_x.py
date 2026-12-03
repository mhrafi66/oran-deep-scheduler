#!/usr/bin/env python3
"""Matched X evaluation on the campaign's common development scenarios. The scenario definition is shared with the
native RWT evaluate(): layout = cohort = seed, channel_seed = event_seed(seed,'rwt-fading'), prices 0.1, the same
TemporalWorld/Sionna decoder. Weights: starting model (learner.x_initial from the strict-loaded checkpoint) and the
trained checkpoint, greedy and sampled, plus the reported SU-PF baseline. Per-QoS bytes come from the closed-cell ledgers."""
import argparse, json, os, sys, time, hashlib
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--config', required=True)
ap.add_argument('--checkpoint', required=True); ap.add_argument('--seeds', type=int, nargs='+', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda:0'); a = ap.parse_args()
root = Path(a.source).resolve()
# Mirror timed_x.py + x_replicate_train.py path insertions exactly: the checkpoint runtime contract hashes the distribution
# list, which counts the tree's src/*.egg-info once per sys.path occurrence.
for p in (root / 'scripts', root / 'src', root): sys.path.insert(0, str(p))
sys.path[:0] = [str(root / 'scripts'), str(root / 'src'), str(root)]
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1'))); torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.campaign_contract import validate_config, source_fingerprint, atomic_json
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio import temporal_collection as TC
from oran_scheduler.rl.portfolio.checkpoint_v2 import load_checkpoint
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.event_rng import event_seed
from oran_scheduler.utils.repro_trace import digest
from run_phase4_portfolio_world_smoke import ACTORS
config = validate_config(json.loads((root / 'configs' / a.config).read_text())); fp = source_fingerprint(root)
bootstrap(config['seed'], 'X'); actor = ACTORS['X']().to(a.device); learner = IndependentLearner('X', actor, config)
saved = load_checkpoint(Path(a.checkpoint), source_hash=fp, config=config, learner=learner, duals=WServiceDualController())
trained = {k: v.detach().clone() for k, v in actor.state_dict().items()}; initial = learner.x_initial
protocol = TemporalProtocol(**config['temporal']); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
WORLD = {}; _init = TC.TemporalWorld.__init__
def init(self, *x, **k): _init(self, *x, **k); WORLD['w'] = self
TC.TemporalWorld.__init__ = init
rows = []
units = [(s, w, m) for s in a.seeds for w in ('initial', 'trained') for m in ('greedy', 'sampled')] + [(s, 'SU-PF', 'PF') for s in a.seeds]
for seed, w, mode in units:
    if w != 'SU-PF': actor.load_state_dict(initial if w == 'initial' else trained, strict=True)
    actor.eval(); torch.manual_seed(seed + 777); torch.cuda.synchronize(); t = time.perf_counter()
    with torch.no_grad():
        row, _ = TC.collect_temporal('PF' if w == 'SU-PF' else 'X', None if w == 'SU-PF' else actor, protocol, layout_seed=seed, cohort_seed=seed,
                                     prices=torch.full((21, 43), .1, dtype=torch.float64), device=a.device, greedy=mode == 'greedy',
                                     record=False, channel_seed=event_seed(seed, 'rwt-fading') % (2**31 - 1))
    torch.cuda.synchronize(); el = time.perf_counter() - t
    closed = [WORLD['w'].net.cells[c].world.closed for c in range(21)]
    by = lambda k: [sum(getattr(x, k)[i] for x in closed) for i in range(3)]
    off, fail = by('offered_by_class'), by('failed_by_class')
    r = dict(label=f'{w}_{mode}' if w != 'SU-PF' else 'SU-PF', seed=seed, weights_sha256=digest(actor.state_dict()) if w != 'SU-PF' else None,
             offered_bytes=row['offered_bytes'], timely_bytes=row['timely_bytes'], timely_fraction=row['timely_bytes'] / max(1, row['offered_bytes']),
             offered_by_class=off, timely_by_class=[o - f for o, f in zip(off, fail)], physical_ttis=row['physical_ttis'],
             assignments=row['scheduled_user_rbg_assignments'], collection_s=el)
    atomic_json(out / f"{r['label']}_{seed}.json", r); rows.append(r); print(json.dumps(r), flush=True)
atomic_json(out / 'summary.json', dict(architecture='X', source_sha256=fp, checkpoint=a.checkpoint,
            checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(), next_cohort=saved['next_cohort'],
            scenario='layout=cohort=seed; channel_seed=event_seed(seed,rwt-fading); prices 0.1', rows=rows))
