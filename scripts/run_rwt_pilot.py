#!/usr/bin/env python3
"""One independent bounded R, W or T pilot; no job submission."""
import argparse,json,os,sys,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--resume',type=Path)
    p.add_argument('--preflight',action='store_true');p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--one-seed',action='store_true');p.add_argument('--evaluate',action='store_true')
    p.add_argument('--max-cohorts-this-invocation',type=int)
    p.add_argument('--seconds',type=int,default=6600);p.add_argument('--safety-seconds',type=int,default=300)
    args=p.parse_args()
    if args.seconds<=args.safety_seconds or args.safety_seconds<1:raise ValueError('Invalid wall-clock budget')
    if args.max_cohorts_this_invocation is not None and args.max_cohorts_this_invocation<1:raise ValueError('Invalid cohort count')
    if args.evaluate:raise ValueError('Use --evaluate-only in a separate allocation; pilot training reserves its safety margin')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from oran_scheduler.rl.portfolio.rwt.runtime import Pilot,evaluate,validate
    from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint
    config=json.loads(args.config.read_text());protocol=validate(config)
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    if (ROOT/'RWT_SOURCE_SHA256').exists() and (ROOT/'RWT_SOURCE_SHA256').read_text().strip()!=source_fingerprint(ROOT):
        raise RuntimeError('Release fingerprint mismatch')
    pilot=Pilot(config,ROOT,args.device)
    if args.preflight:
        print(json.dumps(dict(preflight=True,contract=pilot.contract,main_ttis=protocol.total*config['cohorts'],
            phases=[pilot.curriculum.phase(i) for i in range(config['cohorts'])]),indent=2));return
    if args.evaluate_only and args.resume is None:raise ValueError('--evaluate-only requires --resume')
    if args.output.exists():raise FileExistsError('Choose a new output directory, including for a resume continuation')
    args.output.mkdir(parents=True)
    if args.resume:pilot.load(args.resume)
    atomic_json(args.output/'provenance.json',pilot.contract)
    atomic_json(args.output/'invocation.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
    stop=[False]
    def request_stop(*_):stop[0]=True
    signal.signal(signal.SIGUSR1,request_stop);signal.signal(signal.SIGTERM,request_stop)
    start=time.monotonic();elapsed_max=0.;count=0
    checkpoint=args.output/f'cohort_{pilot.curriculum.next_cohort:03d}.pt';pilot.save(checkpoint)
    if not args.evaluate_only:
        while pilot.curriculum.next_cohort<config['cohorts']:
            remaining=args.seconds-(time.monotonic()-start)
            if stop[0] or remaining<args.safety_seconds+1.5*elapsed_max:break
            if args.max_cohorts_this_invocation is not None and count>=args.max_cohorts_this_invocation:break
            t=time.monotonic();row=pilot.cohort(args.output);count+=1
            elapsed_max=max(elapsed_max,time.monotonic()-t)
            checkpoint=args.output/f'cohort_{pilot.curriculum.next_cohort:03d}.pt';pilot.save(checkpoint)
            atomic_json(args.output/'latest.json',dict(checkpoint=str(checkpoint.resolve()),completed=pilot.curriculum.next_cohort))
            print(json.dumps(dict(cohort=row['cohort'],timely_fraction=row['metrics']['timely_fraction'],
                main_ttis=pilot.learner.world_ttis,teacher_ttis=pilot.teacher_ttis,checkpoint=str(checkpoint))),flush=True)
    if args.evaluate_only:
        evaluate(pilot,args.output/'evaluation',one_seed=args.one_seed)
    from oran_scheduler.rl.portfolio.rwt.report import write_report
    write_report(pilot,args.output,checkpoint)
    print(args.output/'morning_report.md')
if __name__=='__main__':main()
