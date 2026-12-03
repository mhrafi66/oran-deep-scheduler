#!/usr/bin/env python3
"""Independent reduced-world training acceptance. Full-scale launch is gated."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from oran_scheduler.rl.portfolio.campaign_contract import (
    validate_config,source_fingerprint,require_full_scale_audit,atomic_json)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--cohorts',type=int,default=3,help='Absolute completed cohort target')
    parser.add_argument('--calibration',type=Path,help='Source-bound held-out P report/ACK forecasts')
    parser.add_argument('--device',choices=('cuda:0','cpu'),default='cuda:0',
                        help='CPU is a bounded diagnostic backend; CHPC acceptance requires CUDA')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--audit',type=Path,default=Path('docs/FINAL_ASTRA_AUDIT.json'))
    args=parser.parse_args()
    config=validate_config(json.loads(args.config.read_text()))
    root=Path(__file__).resolve().parents[1]
    fingerprint=source_fingerprint(root)
    if args.preflight:
        print(json.dumps(dict(config=config,source_sha256=fingerprint,
            torch_available=importlib.util.find_spec('torch') is not None,
            sionna_available=importlib.util.find_spec('sionna') is not None,
            full_scale_authorized=False,
            qualification=('Bounded temporal coupled PHY' if 'temporal' in config else 'Historical static pilot')),indent=2))
        return
    if config['mode']=='full-scale':
        require_full_scale_audit(root,args.audit)
        raise RuntimeError('NOT AUTHORIZED: full-budget trainers and physical qualification require independent review')
    if config['architecture']=='P' and ('temporal' not in config or not args.calibration):
        raise RuntimeError('P needs the temporal driver and held-out calibration JSON')
    if args.run_dir is None or not 1<=args.cohorts<=config['max_cohorts']:
        parser.error('Supply --run-dir and a bounded positive --cohorts target')
    import torch
    from run_phase4_portfolio_world_smoke import ACTORS,evaluate_portfolio
    from run_phase6_r_competitive_eval import build_shared_radio
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
    from oran_scheduler.rl.portfolio.physical_returns import completed_cohort_targets
    from oran_scheduler.rl.portfolio.checkpoint_v2 import save_checkpoint,load_checkpoint,runtime_contract
    from dataclasses import asdict
    if args.device=='cpu' and 'temporal' not in config:raise ValueError('CPU diagnostic requires temporal config')
    if args.device=='cuda:0' and not torch.cuda.is_available():raise RuntimeError('Real Sionna training acceptance requires allocated CUDA')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    seed=config['seed'];arch=config['architecture'];device=args.device
    from oran_scheduler.utils.physical_rng import bootstrap
    bootstrap(seed, arch)
    run=args.run_dir.expanduser().resolve();checkpoint=run/'checkpoint.pt'
    if not args.resume and run.exists() and any(run.iterdir()):raise FileExistsError('Refusing to overwrite a campaign')
    run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'runtime.json',runtime_contract())
    actor=ACTORS[arch]().to(device)
    learner=IndependentLearner(arch,actor,config)
    duals=WServiceDualController()
    if arch=='P':
        import hashlib
        from oran_scheduler.rl.portfolio.p_calibration import verify_calibration
        verify_calibration(json.loads(args.calibration.read_text()),config,device,fingerprint,runtime_contract())
        config['calibration_sha256']=hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    reports=[];dual_reports=[];start=0;next_dual_at=config['dual_interval_world_ttis']
    if args.resume:
        saved=load_checkpoint(checkpoint,source_hash=fingerprint,config=config,learner=learner,duals=duals)
        start=saved['next_cohort'];reports=saved['reports'];dual_reports=saved['dual_reports'];next_dual_at=saved['next_dual_at']
        if start>args.cohorts:raise ValueError('Requested cohort count precedes checkpoint')

    if not args.resume and arch in ('P','S') and 'temporal' in config:
        from oran_scheduler.rl.portfolio.s_teacher import warm_start
        atomic_json(run/'demonstrations.json',warm_start(learner,duals.snapshot()))

    def collect(policy,cohort_seed,*,frames):
        # Fixed physical layout/radio within this dual block. Independent
        # decoding seeds create fresh cohorts with stable UE price identities.
        # Radio creation must not perturb the policy RNG, including on resume.
        from oran_scheduler.rl.portfolio.checkpoint_v2 import rng_state,restore_rng
        if 'temporal' in config:
            from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
            from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
            return collect_temporal(arch,policy,TemporalProtocol(**config['temporal']),layout_seed=seed,
                     cohort_seed=cohort_seed,prices=duals.snapshot(),version=duals.version,
                     device=device,frames=frames)
        prior=rng_state()
        H,report,rates,power,noise=build_shared_radio(seed,config['active_cells'],device)
        restore_rng(prior)
        return evaluate_portfolio(arch=arch,actor=policy,seed=cohort_seed,
            active_cells=config['active_cells'],packet_bytes=config['packet_bytes'],
            H=H,report=report,rates=rates,power=power,noise=noise,greedy=False,
            record_evidence=True,return_trajectory=True,capture_full_value_frames=frames,
            frozen_service_duals=duals.snapshot(),service_dual_version=duals.version)

    for index in range(start,args.cohorts):
        learner.prepare_collection()
        row,trajectory,frames=collect(actor,seed+1009*index,frames=True)
        update=learner.update(trajectory,frames,duals.snapshot(),tape=row.pop('public_tape',None),
            cohort_seed=seed+1009*index,dual_version=duals.version)
        result=dict(cohort=index,seed=seed+1009*index,timely_bytes=row['timely_bytes'],
            offered_bytes=row['offered_bytes'],assignments=row['scheduled_user_rbg_assignments'],
            update=update,dual_version=duals.version,world_ttis=learner.world_ttis)
        if arch=='T':result.update({k:row.get(k) for k in ('omitted_with_demand','max_eligible','omitted_originals')})
        reports.append(result)
        if learner.world_ttis>=next_dual_at:
            import copy
            frozen=copy.deepcopy(actor).eval().requires_grad_(False)
            targets=[];ids=[]
            for j in range(4):
                eval_seed=seed+500000+index*1009+j*103
                _,etraj=collect(frozen,eval_seed,frames=False)
                targets.append(completed_cohort_targets(etraj,duals.snapshot()))
                ids.append(f'layout-{seed}-block-{duals.version}-cohort-{eval_seed}')
            dual_reports.append(asdict(duals.update_from_completed_evaluations(targets,ids)))
            next_dual_at+=config['dual_interval_world_ttis']
            if arch=='S':learner.mpo.on_dual_change(duals.version)
            if arch=='P':
                learner.p_labels.clear()
                learner.label_version=duals.version
        # X evidence-gated learners checkpoint only between gate blocks; a partial block is recollected on resume.
        if learner.commit_boundary():
            save_checkpoint(checkpoint,source_hash=fingerprint,config=config,learner=learner,duals=duals,
                next_cohort=index+1,reports=reports,dual_reports=dual_reports,next_dual_at=next_dual_at)
        atomic_json(run/'results.json',dict(schema='phase4-integrated-v2',config=config,
            source_sha256=fingerprint,training_device=device,runtime=runtime_contract(),reports=reports,dual_reports=dual_reports,
            next_cohort=index+1,full_scale_authorized=False,
            qualification='Bounded physical engineering check'))
        print('COHORT_COMMITTED',json.dumps(result),flush=True)


if __name__=='__main__':main()
