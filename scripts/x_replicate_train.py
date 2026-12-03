#!/usr/bin/env python3
"""Bounded X training replicate (CPU or CUDA) against a given source checkout, resumable per cohort.

Mirrors scripts/run_phase4_integrated.py for X with one experiment-only knob: --behavior-seed-offset changes ONLY the
policy-sampling generator seed (world, traffic, radio, decode RNG, initial actor and critic are unchanged).
Offset 0 uses the native generator seed (reproduces the native run exactly)."""
import argparse, json, os, sys, time, copy
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1],
                    help='source checkout to import (default: this checkout; pass the reference checkout for the reference arm)'); ap.add_argument('--config', default='temporal/X.json')
    ap.add_argument('--run-dir', type=Path, required=True); ap.add_argument('--cohorts', type=int, default=4)
    ap.add_argument('--behavior-seed-offset', type=int, default=0); ap.add_argument('--device', default='cpu')
    ap.add_argument('--save-steps', action='store_true')
    a = ap.parse_args()
    root = a.source.resolve()
    for p in (root / 'scripts', root / 'src', root):
        sys.path.insert(0, str(p))
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1'))); torch.use_deterministic_algorithms(True)
    from oran_scheduler.rl.portfolio.campaign_contract import validate_config, source_fingerprint, atomic_json
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
    from oran_scheduler.rl.portfolio.checkpoint_v2 import save_checkpoint, load_checkpoint, runtime_contract
    from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
    from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTrajectoryCollector
    from oran_scheduler.rl.portfolio.network_models import capture_public_frame
    from oran_scheduler.rl.portfolio.physical_returns import completed_cohort_targets, assert_original_packet_reward_reconciles
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.utils.physical_rng import bootstrap
    from oran_scheduler.utils.repro_trace import digest
    from run_phase4_portfolio_world_smoke import ACTORS
    config = validate_config(json.loads((root / 'configs' / a.config).read_text()))
    if config['architecture'] != 'X' or 'temporal' not in config: raise SystemExit('X temporal config required')
    fp = source_fingerprint(root); seed = config['seed']; dev = a.device
    bootstrap(seed, 'X')
    actor = ACTORS['X']().to(dev); learner = IndependentLearner('X', actor, config); duals = WServiceDualController()
    run = a.run_dir.resolve(); run.mkdir(parents=True, exist_ok=True); ck = run / 'checkpoint.pt'
    meta = dict(source_sha256=fp, source_root=str(root), behavior_seed_offset=a.behavior_seed_offset, device=dev,
                initial_actor_sha256=digest(actor.state_dict()))
    reports, start = [], 0
    if ck.exists():
        saved = load_checkpoint(ck, source_hash=fp, config=config, learner=learner, duals=duals)
        start, reports = saved['next_cohort'], saved['reports']   # cohorts after the last boundary are recollected
        prior = json.loads((run / 'replicate.json').read_text())
        if prior['behavior_seed_offset'] != a.behavior_seed_offset or prior['initial_actor_sha256'] != meta['initial_actor_sha256']:
            raise SystemExit('Resume with a different replicate identity')
    else:
        atomic_json(run / 'replicate.json', meta); atomic_json(run / 'runtime.json', runtime_contract())
        if a.save_steps:
            (run / 'steps').mkdir(exist_ok=True); torch.save(actor.state_dict(), run / 'steps' / 'initial.pt')
    protocol = TemporalProtocol(**config['temporal'])
    for index in range(start, a.cohorts):
        t0 = time.time(); learner.prepare_collection(); cohort_seed = seed + 1009 * index
        ps = None if a.behavior_seed_offset == 0 else cohort_seed + 7919 * a.behavior_seed_offset
        with torch.no_grad():
            world = TemporalWorld(protocol, layout_seed=seed, cohort_seed=cohort_seed, prices=duals.snapshot(),
                                  version=duals.version, device=dev)
            col = PortfolioPhysicalTrajectoryCollector('X'); frames = []; assigned = 0
            for t in range(protocol.total):
                frames.append(capture_public_frame(world.net.states))
                tr, decisions, snaps = world.policy_step('X', actor, greedy=False, record=True, policy_seed=ps)
                col.append(tr, actors=snaps)
                assigned += sum(int((d.allocation.candidate_by_user_slot >= 0).sum()) for d in decisions.values())
            closed = [world.net.cells[c].world.closed for c in range(21)]
            offered, timely = sum(x.offered_bytes for x in closed), sum(x.timely_bytes for x in closed)
            traj = col.freeze()
            assert_original_packet_reward_reconciles(completed_cohort_targets(traj, duals.snapshot()), timely)
        update = learner.update(traj, tuple(frames), duals.snapshot(), cohort_seed=cohort_seed, dual_version=duals.version)
        result = dict(cohort=index, seed=cohort_seed, policy_seed=ps, timely_bytes=timely, offered_bytes=offered,
                      assignments=assigned, update=update, world_ttis=learner.world_ttis, seconds=round(time.time() - t0, 1))
        reports.append(result)
        boundary = getattr(learner, 'commit_boundary', lambda: True)()
        if boundary:   # X evidence-gated learners checkpoint only between gate blocks
            save_checkpoint(ck, source_hash=fp, config=config, learner=learner, duals=duals, next_cohort=index + 1,
                            reports=reports, dual_reports=[], next_dual_at=config['dual_interval_world_ttis'])
        result['checkpointed'] = boundary
        if a.save_steps: torch.save(actor.state_dict(), run / 'steps' / f'cohort{index:02d}.pt')
        atomic_json(run / 'results.json', dict(meta, config=config, reports=reports, next_cohort=index + 1))
        print('COHORT_COMMITTED', json.dumps(dict(cohort=index, timely=timely, assigned=assigned, seconds=result['seconds'],
              gate=(update.get('x_gate') or {}).get('decision'), p=(update.get('x_gate') or {}).get('p_value'),
              actor=[(r.get('accepted'), r.get('reason')) for r in (update['actor'] if isinstance(update['actor'], list) else [])])), flush=True)

if __name__ == '__main__': main()
