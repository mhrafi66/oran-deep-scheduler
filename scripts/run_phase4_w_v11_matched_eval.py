#!/usr/bin/env python3
"""v1.1 W: matched, read-only corrected-PHY checkpoint evaluation.

Compare W at its deterministic v1.0 initialization, the trained v1.0 W
checkpoint, and corrected reported-CSI SU-PF on the SAME held-out radio seeds.
No optimizer step, no checkpoint writes; this is deliberately only a reduced
three-active-cell/two-UE 18-PRB evaluation, NOT the final full-scale benchmark.

  python -u scripts/run_phase4_w_v11_matched_eval.py \\
      --checkpoint ~/ORAN_V10_W_RUN/w_v10_checkpoint.pt \\
      --out-dir ~/ORAN_V11_W_PAIRED --scenarios 4 --mode greedy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from run_phase4_w_constrained_cohorts import source_hash as v10_source_hash
from run_phase6_r_competitive_eval import build_shared_radio, evaluate_policy
from run_phase4_portfolio_world_smoke import evaluate_portfolio
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.physical_returns import completed_cohort_targets


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_checkpoint(checkpoint: dict, current_source_hash: str) -> dict:
    if not isinstance(checkpoint, dict) or checkpoint.get('schema') != 'W-v10-constrained-bounded-cohorts':
        raise ValueError('Expected v1.0 W constrained-cohort checkpoint')
    if checkpoint.get('source_sha256') != current_source_hash:
        raise ValueError('W checkpoint source differs from current code; refuse evaluation')
    cfg = checkpoint.get('config')
    if not isinstance(cfg, dict) or not isinstance(cfg.get('seed'), int):
        raise ValueError('W checkpoint training seed/config missing')
    if (cfg.get('active_cells') not in (2,3) or cfg.get('packet_bytes') not in (64,128,256)
            or not isinstance(checkpoint.get('next_episode'), int)
            or checkpoint['next_episode'] < 1):
        raise ValueError('W checkpoint config or training counter invalid')
    if (not isinstance(checkpoint.get('modules'), dict)
            or 'actor' not in checkpoint['modules']
            or not isinstance(checkpoint.get('service_dual_controller'), dict)):
        raise ValueError('W actor or service-price state absent')
    prices = checkpoint['service_dual_controller']
    if not isinstance(prices.get('values'), torch.Tensor) or prices['values'].shape != (21,43):
        raise ValueError('W full-pool 21x43 prices missing')
    if (not bool(torch.isfinite(prices['values']).all())
            or bool((prices['values'] < 0).any()) or bool((prices['values'] > 20).any())):
        raise ValueError('W service prices invalid')
    return cfg


def aggregate(rows: list[dict]) -> dict:
    """Paired sums, not comparisons between different physical scenarios."""
    if not rows:
        raise ValueError('Cannot compare an empty held-out evaluation')
    names = ('W_initial','W_trained','SU_PF_reported')
    totals = {}
    for name in names:
        obs = [r['policies'][name] for r in rows]
        offered = sum(r['offered_bytes'] for r in obs)
        timely = sum(r['timely_bytes'] for r in obs)
        costs = sum(r.get('cost_sum',0.) for r in obs)
        totals[name] = dict(offered_bytes=offered, timely_bytes=timely,
            delivery_fraction=timely/offered if offered else None,
            cost_sum=costs, mean_jain=sum(r['packet_completion_jain'] for r in obs)/len(obs),
            mean_assignments=sum(r['scheduled_user_rbg_assignments'] for r in obs)/len(obs))
    differences = {}
    for other in ('W_initial','SU_PF_reported'):
        deltas = [int(r['policies']['W_trained']['timely_bytes'])
                  - int(r['policies'][other]['timely_bytes']) for r in rows]
        differences['trained_minus_'+other] = dict(
            paired_byte_differences=deltas, mean_delta_bytes=sum(deltas)/len(deltas),
            positive=sum(x>0 for x in deltas), equal=sum(x==0 for x in deltas),
            negative=sum(x<0 for x in deltas))
    return dict(num_scenarios=len(rows),totals=totals,paired=differences,
                qualification='Tiny reduced 3-active-cell/18-PRB held-out pilot; no full-scale claims.')


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.incomplete')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2)+'\n')
    os.replace(tmp,path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--scenarios',type=int,default=4)
    p.add_argument('--seed',type=int,default=None,help='Held-out seed (default training seed+2,000,000)')
    p.add_argument('--mode',choices=('greedy','sampled'),default='greedy')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.scenarios<1 or args.scenarios>40:
        p.error('This is a bounded 1..40 scenario pilot')
    if not torch.cuda.is_available():
        raise RuntimeError('Real Sionna evaluation requires an allocated cuda:0 GPU')
    torch.set_num_threads(4)
    device='cuda:0'
    checkpoint_path=args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    ck_hash=sha256_file(checkpoint_path)
    current_source_hash=v10_source_hash()
    ckpt=torch.load(checkpoint_path,weights_only=True,map_location='cpu')
    cfg=validate_checkpoint(ckpt,current_source_hash)
    heldout_seed=cfg['seed']+2_000_000 if args.seed is None else args.seed
    if heldout_seed<0 or heldout_seed in {cfg['seed']+i*1009 for i in range(6)}:
        raise ValueError('Held-out seed overlaps training/invalid seed')

    prices=ckpt['service_dual_controller']['values'].detach().cpu().double()
    version=int(ckpt['service_dual_controller']['version'])
    torch.manual_seed(cfg['seed'] + ord('W'))
    initial=WWholeGroupActor().to(device).eval().requires_grad_(False)
    trained=WWholeGroupActor().to(device).eval().requires_grad_(False)
    trained.load_state_dict(ckpt['modules']['actor'],strict=True)

    root=args.out_dir.expanduser().resolve()
    file=root/'scenarios.jsonl'
    if args.resume:
        if not file.is_file() or not (root/'manifest.json').is_file():
            raise FileNotFoundError('Cannot resume without prior manifest and scenarios')
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError('Refusing to overwrite an existing held-out evaluation')
    root.mkdir(parents=True,exist_ok=True)
    config=dict(checkpoint_sha256=ck_hash,source_sha256=current_source_hash,
                trained_cohorts=int(ckpt['next_episode']),seed=heldout_seed,
                scenarios=args.scenarios,mode=args.mode,
                active_cells=cfg['active_cells'],packet_bytes=cfg['packet_bytes'],
                dual_version=version)
    manifest=root/'manifest.json'
    if args.resume:
        old=json.loads(manifest.read_text())
        if old != config:
            raise ValueError('Cannot resume a different checkpoint, configuration or seed set')
    else:
        _atomic_json(manifest,config)
    rows=[]
    if file.exists():
        rows=[json.loads(x) for x in file.read_text().splitlines() if x.strip()]
        if len(rows)>args.scenarios or any(r['index']!=i or r['seed']!=heldout_seed+i*1009
                                            for i,r in enumerate(rows)):
            raise ValueError('Existing matched scenarios are inconsistent')
    for i in range(len(rows),args.scenarios):
        seed=heldout_seed+i*1009
        H,report,rates,power,noise=build_shared_radio(seed,cfg['active_cells'],device)
        policies={}
        with torch.no_grad():
            for name,actor in (('W_initial',initial),('W_trained',trained)):
                # Equal physical scenarios and common random numbers for sampled
                # categorical decisions; different policies can still take different actions.
                torch.manual_seed(seed+11003)
                random.seed(seed+11003)
                np.random.seed((seed+11003)%(2**32))
                outcome,trajectory=evaluate_portfolio(
                    arch='W',actor=actor,seed=seed,active_cells=cfg['active_cells'],
                    packet_bytes=cfg['packet_bytes'],H=H,report=report,rates=rates,
                    power=power,noise=noise,greedy=args.mode=='greedy',
                    record_evidence=True,return_trajectory=True,
                    frozen_service_duals=prices,service_dual_version=version)
                targets=completed_cohort_targets(trajectory,prices)
                if targets.dual_version != version:
                    raise RuntimeError('Held-out W dual version changed inside cohort')
                policies[name] = dict(
                    timely_bytes=int(outcome['timely_bytes']),
                    offered_bytes=int(outcome['offered_bytes']),
                    failed_bytes=int(outcome['failed_bytes']),
                    packet_completion_jain=float(outcome['packet_completion_jain']),
                    scheduled_user_rbg_assignments=int(outcome['scheduled_user_rbg_assignments']),
                    mu_mimo_rbgs=int(outcome['mu_mimo_rbgs']),
                    cost_sum=float(targets.feedback[:,:,1:].sum()),
                    positive_constraint_components=int((targets.feedback[:,:,1:].sum(0)>0).sum()))
            pf=evaluate_policy(name='SU_PF_reported',actor=None,seed=seed,
                active_cells=cfg['active_cells'],packet_bytes=cfg['packet_bytes'],
                H=H,report=report,rates=rates,power=power,noise=noise,
                serve_tail=True,align_grant_re=True,zero_prices=True)
            policies['SU_PF_reported'] = dict(
                timely_bytes=int(pf['timely_bytes']),offered_bytes=int(pf['offered_bytes']),
                failed_bytes=int(pf['failed_bytes']),
                packet_completion_jain=float(pf['packet_completion_jain']),
                scheduled_user_rbg_assignments=int(pf['scheduled_user_rbg_assignments']),
                mu_mimo_rbgs=int(pf['mu_mimo_rbgs']),
                cost_sum=float(sum(sum(row) for row in pf['closed_costs'])))
        row=dict(index=i,seed=seed,policies=policies)
        with file.open('a') as f:
            f.write(json.dumps(row,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        rows.append(row)
        print('W_V11_MATCHED_SCENARIO',json.dumps(dict(index=i,seed=seed,
              bytes={n:v['timely_bytes'] for n,v in policies.items()})),flush=True)
        del H,report,rates
        torch.cuda.empty_cache()
    summary=dict(schema='W-v11-matched-heldout-pilot',config=config,
                 stats=aggregate(rows))
    _atomic_json(root/'summary.json',summary)
    if sha256_file(checkpoint_path)!=ck_hash or v10_source_hash()!=current_source_hash:
        raise RuntimeError('Checkpoint or source changed during read-only evaluation')
    print('W_V11_MATCHED_EVAL_COMPLETE',json.dumps(summary,sort_keys=True),flush=True)


if __name__ == '__main__':
    main()
