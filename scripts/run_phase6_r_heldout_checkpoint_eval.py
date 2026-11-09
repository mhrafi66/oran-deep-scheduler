#!/usr/bin/env python3
"""Read-only held-out matched-seed Architecture R checkpoint comparison.

Uses the already validated Slice 5E2 physical episode producer without
optimizer updates, and keeps the 5E2 30-episode checkpoint immutable.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_heldout_metrics import paired_row, summarize_pairs
from oran_scheduler.rl.phase6_r_iterative_training import FORMAT
from scripts.run_phase6_r_5e2_training import produce_physical_episode


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_models(baseline_path: Path, trained_path: Path):
    base = torch.load(baseline_path, weights_only=True, map_location='cpu')
    trained = torch.load(trained_path, weights_only=True, map_location='cpu')
    if base.get('stage') != 'architecture-R-first-real-physical-ppo-update':
        raise ValueError('Invalid trusted baseline checkpoint')
    if trained.get('format') != FORMAT or trained.get('completed') != 30:
        raise ValueError('Expected the completed 30-episode Slice 5E2 checkpoint')
    if trained.get('seed') != 20261110:
        raise ValueError('Unexpected training campaign seed')
    return (base['actor'], base['critic']), (trained['actor'], trained['critic'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episodes', type=int, default=12)
    ap.add_argument('--seed', type=int, default=20270301)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--baseline', type=Path, default=Path.home() / 'ORAN_PhaseVI_R_5E1_first_update.pt')
    ap.add_argument('--trained', type=Path, default=Path.home() / 'ORAN_PhaseVI_R_5E2_campaign/latest.pt')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if args.episodes < 1 or args.seed < 0:
        raise ValueError('Invalid episode count or seed')
    if args.seed == 20261110:
        raise ValueError('Do not evaluate on the training campaign seed')
    if not torch.cuda.is_available():
        raise RuntimeError('Sionna physical evaluation requires an allocated CUDA GPU')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    probe = torch.empty(1, device='cuda:0'); del probe

    baseline_path = args.baseline.expanduser().resolve()
    trained_path = args.trained.expanduser().resolve()
    basehash, trainedhash = checksum(baseline_path), checksum(trained_path)
    baseline, trained = read_models(baseline_path, trained_path)
    actor = RRelationalActor().to('cuda:0').eval()
    critic = RNetworkV64().to('cuda:0').eval()
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pairs = out / 'pairs.jsonl'
    rows = []
    if pairs.exists():
        if not args.resume:
            raise FileExistsError(f'Refuse to overwrite previous evaluation: {pairs}')
        rows = [json.loads(line) for line in pairs.read_text().splitlines() if line.strip()]
        if rows:
            summarize_pairs(rows)  # raises on incomplete/reordered rows
        if any(r['baseline_checkpoint_sha256'] != basehash or
               r['trained_checkpoint_sha256'] != trainedhash or
               r['scenario_seed'] != args.seed + r['episode_index'] * 1009
               for r in rows):
            raise ValueError('Resume source checkpoints/seed do not match previous evaluation')
        if len(rows) > args.episodes:
            raise ValueError('Previous evaluation has more episodes than requested')
    for i in range(len(rows), args.episodes):
        stats = []
        for name, (actor_state, critic_state) in (
            ('baseline_5e1', baseline), ('trained_5e2', trained)
        ):
            actor.load_state_dict(actor_state, strict=True)
            critic.load_state_dict(critic_state, strict=True)
            actor.eval(); critic.eval()
            with torch.no_grad():
                batch, physical = produce_physical_episode(actor, critic, i, args.seed)
            assert not any(p.grad is not None for p in actor.parameters())
            assert not any(p.grad is not None for p in critic.parameters())
            del batch
            gc.collect()
            torch.cuda.empty_cache()
            stats.append(physical)
            print('R_HELDOUT_PHYSICAL_EVAL_PASS', name, i, json.dumps(physical, sort_keys=True), flush=True)
        row = paired_row(i, baseline=stats[0], trained=stats[1],
                         base_sha256=basehash, trained_sha256=trainedhash)
        with pairs.open('a') as f:
            f.write(json.dumps(row, sort_keys=True) + '\n')
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        print('R_HELDOUT_MATCHED_SEED_PAIR_PASS', json.dumps(row, sort_keys=True), flush=True)
    summary = summarize_pairs(rows)
    tmp = out / 'summary.json.partial'
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, out / 'summary.json')
    print('R_HELDOUT_COMPARISON_COMPLETE', json.dumps(summary, sort_keys=True), flush=True)
    print('R_HELDOUT_NO_OPTIMIZER_UPDATES_PASS', flush=True)


if __name__ == '__main__':
    main()
