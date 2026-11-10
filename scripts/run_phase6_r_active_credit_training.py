#!/usr/bin/env python3
"""Controlled active-cell credit ablation: fresh 3-cell Sionna PPO episodes.

Starts from the exact same frozen pre-competition checkpoint as the existing
30-episode multicell campaign, using the exact same channel/traffic seeds.
Uses a separate output directory and distinct provenance. Never overwrites
or modifies the published original competitive training checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import run_phase6_r_competitive_training as original
from oran_scheduler.rl.phase6_r_actor import RRelationalActor
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_iterative_training import FORMAT, run_campaign
from oran_scheduler.rl.phase6_r_active_credit import active_centered_actor_credit

MODE = 'active3-centered-genuine-only-v1'


def checked_provenance(run_dir: Path, *, active_cells: int, seed: int, parent: Path):
    """Refuse cross-mode, cross-seed, or cross-checkpoint resume."""
    record = {
        'credit_mode': MODE, 'active_cells': active_cells, 'seed': seed,
        'checkpoint_sha256': original.competition.sha(parent),
        'scenario_format': 'r-multicell-two-ue-stationary-v1',
    }
    file = run_dir / 'active_credit_provenance.json'
    if file.exists():
        if json.loads(file.read_text()) != record:
            raise ValueError('Active-credit campaign provenance mismatch')
    else:
        if (run_dir / 'latest.pt').exists():
            raise ValueError('An unverified checkpoint already exists in run directory')
        run_dir.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episodes', type=int, default=2,
                    help='Target cumulative episodes, including completed ones on resume')
    ap.add_argument('--seed', type=int, default=20271190)
    ap.add_argument('--active-cells', type=int, choices=(3,), default=3)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--init-checkpoint', type=Path,
                    default=Path.home() / 'ORAN_PhaseVI_R_5E2_campaign/latest.pt')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if args.episodes < 1 or args.seed < 0:
        raise ValueError('Invalid requested episodes/seed')
    if not torch.cuda.is_available():
        raise RuntimeError('Allocated CUDA device required')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.empty(1, device='cuda:0')
    run_dir = args.run_dir.expanduser().resolve()
    init = args.init_checkpoint.expanduser().resolve()
    if not init.is_file():
        raise FileNotFoundError(init)
    parent_state = torch.load(init, weights_only=True, map_location='cpu')
    if parent_state.get('format') != FORMAT or parent_state.get('completed') != 30:
        raise ValueError('Expected completed frozen 30-episode 5E2 parent checkpoint')
    provenance = checked_provenance(run_dir, active_cells=args.active_cells,
                                     seed=args.seed, parent=init)
    actor = RRelationalActor().to('cuda:0').eval()
    critic = RNetworkV64().to('cuda:0').eval()
    if not args.resume:
        actor.load_state_dict(parent_state['actor'], strict=True)
        critic.load_state_dict(parent_state['critic'], strict=True)
    print('R_ACTIVE_CREDIT_CAMPAIGN_START', json.dumps(provenance, sort_keys=True), flush=True)
    print('R_ACTIVE_CREDIT_GPU', torch.cuda.get_device_name(0), flush=True)

    def producer(a, c, episode, seed):
        with torch.no_grad():
            mb, physical = original.produce_competitive_episode(
                a, c, episode, seed, args.active_cells)
            corrected, diagnostics = active_centered_actor_credit(
                mb, active_cells=args.active_cells)
        physical['actor_credit_mode'] = MODE
        physical['actor_credit_diagnostics'] = diagnostics
        print('R_ACTIVE_CREDIT_DIAGNOSTIC', json.dumps({
            'episode': episode + 1, **diagnostics}, sort_keys=True), flush=True)
        return corrected, physical

    run_campaign(actor=actor, critic=critic, episode_producer=producer,
                 run_dir=run_dir, episodes=args.episodes, seed=args.seed,
                 actor_lr=1e-5, critic_lr=2e-5, resume=args.resume)
    print('R_ACTIVE_CREDIT_TRAINING_COMPLETE', args.episodes, flush=True)


if __name__ == '__main__':
    main()
