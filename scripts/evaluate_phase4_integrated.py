#!/usr/bin/env python3
"""Matched held-out greedy AND sampled evaluation; no optimizer updates."""
import argparse
import copy
import json
import hashlib
from pathlib import Path
import torch
from run_phase4_portfolio_world_smoke import ACTORS,evaluate_portfolio
from run_phase6_r_competitive_eval import build_shared_radio,evaluate_policy
from oran_scheduler.rl.portfolio.acceptance_checks import assert_held_out
from oran_scheduler.rl.portfolio.campaign_contract import validate_config,source_fingerprint,atomic_json
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.checkpoint_v2 import load_checkpoint,rng_state,restore_rng,runtime_contract
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.rl.portfolio.w_greedy_diagnostics import audit_w_logits,summarize_w_diagnostics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--scenarios',type=int,default=4)
    parser.add_argument('--seed',type=int,default=22490017)
    parser.add_argument('--w-prior',choices=('checkpoint','annealed'),default='checkpoint')
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError('Refusing to overwrite evaluation evidence')
    if args.scenarios<1 or not torch.cuda.is_available():raise RuntimeError('Positive scenario count and allocated CUDA required')
    config=validate_config(json.loads(args.config.read_text()));arch=config['architecture']
    if config['mode']!='acceptance' or (arch=='P' and not args.calibration):raise RuntimeError('Only implemented reduced-world training checkpoints supported')
    torch.set_num_threads(4);device='cuda:0'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    from oran_scheduler.utils.physical_rng import bootstrap
    bootstrap(config['seed'], arch)
    actor=ACTORS[arch]().to(device);learner=IndependentLearner(arch,actor,config)
    if arch=='P':config['calibration_sha256']=hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    initial=copy.deepcopy(actor).eval()
    root=Path(__file__).resolve().parents[1];fingerprint=source_fingerprint(root)
    checkpoint=load_checkpoint(args.checkpoint,source_hash=fingerprint,config=config,learner=learner,duals=WServiceDualController())
    if arch=='S' and learner.teacher_initial is not None:
        initial.load_state_dict(learner.teacher_initial)
    if arch=='X' and learner.x_initial is not None:
        initial.load_state_dict(learner.x_initial)
    evaluation_seeds=[args.seed+i*1009 for i in range(args.scenarios)]
    assert_held_out(evaluation_seeds,config,checkpoint['next_cohort'])
    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    trained=copy.deepcopy(actor).eval()
    if arch=='W':
        # Compare models under the SAME declared prior schedule.
        step=100000 if args.w_prior=='annealed' else int(trained.collected_world_ttis)
        initial.set_collection_step(step);trained.set_collection_step(step)
    rows=[]
    with torch.no_grad():
        for i in range(args.scenarios):
            seed=args.seed+i*1009
            temporal = 'temporal' in config
            if temporal:
                from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
                from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
                from oran_scheduler.simulator.phase4_trace import GrantTrace
                protocol = TemporalProtocol(**config['temporal'])
                def evaluate_arm(arm,model,name,greedy):
                    file = args.out.with_name(f'{args.out.stem}-{i}-{name}.jsonl')
                    file.parent.mkdir(parents=True,exist_ok=True)
                    with file.open('x') as stream:
                        return collect_temporal(arm,model,protocol,layout_seed=seed,cohort_seed=seed,
                                prices=torch.full((21,43),.1,dtype=torch.float64),greedy=greedy,
                                record=arch=='W' and arm!='PF',trace=GrantTrace(stream))
                pf,_ = evaluate_arm('PF',None,'PF',True)
            else:
                H,report,rates,power,noise=build_shared_radio(seed,config['active_cells'],device)
                pf=evaluate_policy(name='SU_PF_reported',actor=None,seed=seed,active_cells=config['active_cells'],
                    packet_bytes=config['packet_bytes'],H=H,report=report,rates=rates,power=power,noise=noise,
                    serve_tail=True,align_grant_re=True,zero_prices=True)
            rows.append(dict(scenario=i,seed=seed,policy='SU_PF_reported',mode='greedy',metrics=pf))
            for mode in ('greedy','sampled'):
                for name,model in (('initial',initial),('trained',trained)):
                    # Independent reset with matched decode events and policy seed.
                    torch.manual_seed(seed+777)
                    if temporal:
                        row,traj=evaluate_arm(arch,model,f'{name}-{mode}',mode=='greedy')
                    else:
                        row,traj=evaluate_portfolio(arch=arch,actor=model,seed=seed,
                            active_cells=config['active_cells'],packet_bytes=config['packet_bytes'],
                            H=H,report=report,rates=rates,power=power,noise=noise,greedy=mode=='greedy',
                            record_evidence=True,return_trajectory=True,
                            frozen_service_duals=torch.full((21,43),.1,dtype=torch.float64),service_dual_version=0)
                    row['policy']=f'{arch}_{name}_{mode}'
                    diagnostic=None
                    if arch=='W':
                        diagnostic=summarize_w_diagnostics([audit_w_logits(model,s.observation.to(device),
                            model.logits(s.observation.to(device))) for r in traj.records for s in r.actors.values()])
                    rows.append(dict(scenario=i,seed=seed,policy=name,mode=mode,metrics=row,w_diagnostic=diagnostic))
    for scenario in range(args.scenarios):
        offered={r['metrics']['offered_bytes'] for r in rows if r['scenario']==scenario}
        if len(offered)!=1 or min(offered)<=0:
            raise ValueError('Matched arms differ in original offered demand')
    failures=[r for r in rows if r['policy']=='trained' and r['mode']=='greedy'
              and r['metrics']['offered_bytes']>0 and r['metrics']['timely_bytes']==0]
    atomic_json(args.out,dict(schema='phase4-integrated-matched-v2',architecture=arch,
        source_sha256=fingerprint,trained_cohorts=checkpoint['next_cohort'],rows=rows,
        checkpoint_sha256=checkpoint_sha256,runtime=runtime_contract(),evaluation_seeds=evaluation_seeds,
        cold_start_prices=.1,evaluation_duals=[[.1]*43 for _ in range(21)],
        dual_protocol='Cold-start fixed prices; not evaluation under calibrated service constraints',
        w_prior=args.w_prior,greedy_zero_service_scenarios=len(failures),
        qualification='Reduced held-out pilot; SU-PF is not Nokia MU PF-Greedy; no statistical superiority claim'))
    print(json.dumps(dict(output=str(args.out),greedy_zero_service_scenarios=len(failures))))
    if failures:raise SystemExit(2)


if __name__=='__main__':main()
