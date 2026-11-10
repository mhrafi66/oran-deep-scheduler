#!/usr/bin/env python3
"""W v0.7: one TRUE physical ACK/cost-return V-MPO actor step on allocated cuda:0.

This is a bounded smoke. The centralized observation-value critic and MPO
eta/KL dual optimizers are not yet integrated. Do not use this as a full W
campaign or as evidence of performance gains.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
from pathlib import Path

import torch

from run_phase6_r_competitive_eval import build_shared_radio
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_physical_vmpo import (
    make_w_physical_actor_batch, w_physical_vmpo_actor_update,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=20490017)
    p.add_argument('--active-cells', type=int, choices=[2, 3], default=3)
    p.add_argument('--packet-bytes', type=int, choices=[64, 128, 256], default=64)
    p.add_argument('--out', type=Path, required=True, help='Fresh results JSON (never overwritten)')
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('W real PHY acceptance requires allocated cuda:0 GPU')
    if args.out.exists() or args.out.with_suffix('.pt').exists():
        raise FileExistsError(f'Refusing to overwrite existing evidence or checkpoint: {args.out}')
    torch.set_num_threads(min(4, int(os.environ.get('OMP_NUM_THREADS', '4'))))
    device = 'cuda:0'
    # Match the established v0.6 smoke ordering: generate the shared radio
    # first, then seed W initialization and categorical exploration.
    H, report, rates, power, noise = build_shared_radio(args.seed, args.active_cells, device)
    torch.manual_seed(args.seed + ord('W'))
    actor = WWholeGroupActor().to(device)
    reference = copy.deepcopy(actor).eval()
    reference.requires_grad_(False)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    # Evaluate ONE genuine seeded complete cohort. Save its before-action W
    # categorical traces and all-cell barrier feedback. No optimizer updates
    # until the full ACK/deadline drain has closed.
    row, trajectory = evaluate_portfolio(
        arch='W', actor=actor.eval(), seed=args.seed,
        active_cells=args.active_cells, packet_bytes=args.packet_bytes,
        H=H, report=report, rates=rates, power=power, noise=noise,
        greedy=False, record_evidence=True, return_trajectory=True,
    )
    if row['timely_bytes'] <= 0:
        raise RuntimeError('No physical timely packet completion: do not train on empty success control')
    frozen_duals = torch.zeros(21, 43, dtype=torch.float64)
    batch = make_w_physical_actor_batch(
        trajectory, frozen_duals,
        allow_zero_baseline_diagnostic=True,
        trace_lambda=0.95,
    )
    actor.train()
    result = w_physical_vmpo_actor_update(
        actor=actor, frozen_reference=reference,
        optimizer=optimizer, batch=batch,
        eta=1.0, alpha=0.1,
    )
    print('W_REAL_PHYSICAL_V_MPO_ACTOR_UPDATE', json.dumps(dataclasses.asdict(result)), flush=True)
    # A complete run includes its optimizer state and RNG for later audit;
    # this is not (yet) a resume-equivalence certified training checkpoint.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out.with_suffix('.pt')
    if ckpt_path.exists():
        raise FileExistsError(f'Refusing to overwrite checkpoint: {ckpt_path}')
    evidence = {
        'schema': 'W-v0.7-real-physical-return-one-step',
        'source': 'Phase-IV-W1; v0.6 21-cell causal physical ACK/cost/ledger',
        'qualification': 'one actor update; ZERO diagnostic value baseline; NO learned centralized critic, dual optimizer, campaign, performance claim',
        'seed': args.seed,
        'smoke': row,
        'actor_update': dataclasses.asdict(result),
        'checkpoint': str(ckpt_path),
        'physical_feedback_shape': list(trajectory.physical_feedback.shape),
        'reference_actor_is_frozen': True,
    }
    checkpoint = {
        'schema': evidence['schema'],
        'seed': args.seed,
        'actor': {k: v.detach().cpu() for k, v in actor.state_dict().items()},
        'reference_actor': {k: v.detach().cpu() for k, v in reference.state_dict().items()},
        'actor_optimizer': optimizer.state_dict(),
        'frozen_duals': frozen_duals,
        'torch_cpu_rng_state': torch.get_rng_state(),
        'torch_cuda_rng_state': torch.cuda.get_rng_state(device),
        'result': dataclasses.asdict(result),
    }
    torch.save(checkpoint, ckpt_path)
    args.out.write_text(json.dumps(evidence, sort_keys=True, indent=2) + '\n')
    print('W_REAL_RETURN_UPDATE_SMOKE_COMPLETE', json.dumps({
        'out': str(args.out), 'checkpoint': str(ckpt_path),
    }), flush=True)


if __name__ == '__main__':
    main()
