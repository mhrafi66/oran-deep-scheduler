#!/usr/bin/env python3
"""Matched bounded X evaluation unit: one (weights, seed, mode) rollout on the native evaluation path.

Same protocol as scripts/evaluate_phase4_integrated.py (layout=cohort=seed, prices 0.1, torch.manual_seed(seed+777)),
plus a full grant/packet trace and native STOP diagnostics from the recorded traces. --weights: initial | trained | PF.
Resumable at the unit level: refuses to overwrite an existing output."""
import argparse, gzip, json, os, sys, time, hashlib
from pathlib import Path
from collections import Counter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1],
                    help='source checkout to import (default: this checkout; pass the reference checkout for the reference arm)'); ap.add_argument('--config', default='temporal/X.json')
    ap.add_argument('--checkpoint', type=Path); ap.add_argument('--weights', choices=('initial', 'trained', 'PF'), required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--mode', choices=('greedy', 'sampled'), default='greedy')
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    if a.out.exists(): print('exists', a.out); return
    root = a.source.resolve()
    for p in (root / 'scripts', root / 'src', root): sys.path.insert(0, str(p))
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1'))); torch.use_deterministic_algorithms(True)
    from oran_scheduler.rl.portfolio.campaign_contract import validate_config, source_fingerprint, atomic_json
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
    from oran_scheduler.rl.portfolio.checkpoint_v2 import load_checkpoint, runtime_contract
    from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_trace import GrantTrace
    from oran_scheduler.utils.physical_rng import bootstrap
    from oran_scheduler.utils.repro_trace import digest
    from run_phase4_portfolio_world_smoke import ACTORS
    config = validate_config(json.loads((root / 'configs' / a.config).read_text()))
    fp = source_fingerprint(root); bootstrap(config['seed'], 'X')
    actor = ACTORS['X']().to(a.device); learner = IndependentLearner('X', actor, config)
    ck_sha = None
    if a.weights != 'PF':
        if a.checkpoint is not None:
            ck_sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
            load_checkpoint(a.checkpoint, source_hash=fp, config=config, learner=learner, duals=WServiceDualController())
            if a.weights == 'initial':
                actor.load_state_dict(learner.x_initial)
        elif a.weights == 'trained':
            raise SystemExit('trained weights need --checkpoint')
    actor.eval(); weights_sha = digest(actor.state_dict()) if a.weights != 'PF' else None
    protocol = TemporalProtocol(**config['temporal'])
    trace_file = a.out.with_suffix('.trace.jsonl.gz'); t0 = time.time()
    torch.manual_seed(a.seed + 777)
    with gzip.open(trace_file, 'wt') as stream, torch.no_grad():
        row, traj = collect_temporal('PF' if a.weights == 'PF' else 'X', None if a.weights == 'PF' else actor, protocol,
                                     layout_seed=a.seed, cohort_seed=a.seed, prices=torch.full((21, 43), .1, dtype=torch.float64),
                                     device=a.device, greedy=a.mode == 'greedy', record=a.weights != 'PF', trace=GrantTrace(stream))
    kinds = Counter(); acks = Counter(); events = Counter()
    with gzip.open(trace_file, 'rt') as f:
        for line in f:
            r = json.loads(line); kinds[r['kind']] += 1
            if r['kind'] == 'feedback': acks['ack' if r.get('ack') else 'nack'] += 1
            if r['kind'] == 'packet_event': events[str(r['event'].get('kind', r['event'].get('event', '?')))] += 1
    stop = dict(goal_genuine=0, goal_stop=0, bundle_genuine=0, bundle_skip=0, bundle_bands=0, residual_genuine_bands=0,
                residual_stop_bands=0, residual_additions=0, goals_scheduled=0)
    if traj is not None:
        for rec in traj.records:
            for c, s in rec.actors.items():
                tr = s.native_trace; gen = s.genuine
                for j in range(4):
                    g = int(tr.goal_actions[j]); b = int(tr.bundle_actions[j])
                    if bool(gen[2 * j]): stop['goal_genuine'] += 1; stop['goal_stop'] += int(g == 0)
                    if g: stop['goals_scheduled'] += 1
                    if bool(gen[2 * j + 1]):
                        stop['bundle_genuine'] += 1; stop['bundle_skip'] += int(b == 0)
                        if b > 0: stop['bundle_bands'] += len(tr.proposals[j][b - 1])
                acts, legal = tr.actions, tr.legal_masks
                genuine_band = legal[..., 0] & legal[..., 1:].any(-1)
                stop['residual_genuine_bands'] += int(genuine_band.sum())
                stop['residual_stop_bands'] += int((genuine_band & (acts == 0)).sum())
                stop['residual_additions'] += int((acts > 0).sum())
    pkt = 128
    out = dict(schema='x-eval-unit-v1', source_sha256=fp, checkpoint_sha256=ck_sha, weights=a.weights, weights_sha256=weights_sha,
               seed=a.seed, mode=a.mode if a.weights != 'PF' else 'PF', device=a.device, runtime=runtime_contract(),
               metrics=dict(row, offered_packets=row['offered_bytes'] // pkt, timely_packets=row['timely_bytes'] // pkt,
                            missed_packets=(row['offered_bytes'] - row['timely_bytes']) // pkt),
               phy=dict(decoded_grants=kinds['decoded_grant'], ack=acks['ack'], nack=acks['nack'], packet_events=dict(events)),
               stop=stop, trace_sha256=hashlib.sha256(trace_file.read_bytes()).hexdigest(), seconds=round(time.time() - t0, 1))
    atomic_json(a.out, out)
    print(json.dumps(dict(seed=a.seed, weights=a.weights, mode=out['mode'], timely_packets=out['metrics']['timely_packets'],
                          offered_packets=out['metrics']['offered_packets'], assignments=row['scheduled_user_rbg_assignments'],
                          stop=stop, seconds=out['seconds'])))

if __name__ == '__main__': main()
