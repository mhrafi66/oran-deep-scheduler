"""Read-only reconstruction with the ORIGINAL v2 policies, PHY and runtime contract."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('v2-tree','checkpoint','matched','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    args=ap.parse_args()
    root=args.v2_tree.resolve()
    if root==Path(__file__).resolve().parents[1]:
        raise ValueError('Provide the historical checkout whose fingerprint generated the checkpoint')
    spec=importlib.util.spec_from_file_location('grant_trace_sink',Path(__file__).resolve().parents[1]/
        'src/oran_scheduler/simulator/phase4_trace.py')
    sink=importlib.util.module_from_spec(spec);spec.loader.exec_module(sink)
    sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    import torch
    import run_phase4_portfolio_world_smoke as portfolio
    import run_phase6_r_competitive_eval as physical
    from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.checkpoint_v2 import load_checkpoint
    from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    manifest=json.loads(args.matched.read_text())
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if (manifest['architecture']!='X' or digest!=manifest['checkpoint_sha256']
            or manifest['source_sha256']!=source_fingerprint(root)):
        raise ValueError('Frozen checkpoint, historical source and evaluation manifest do not agree')
    train=[r for r in manifest['rows'] if r['mode']=='greedy' and r['policy']=='trained' and
           r['metrics']['timely_bytes']==0 and r['metrics']['scheduled_user_rbg_assignments']==756]
    if len(train)!=1:raise ValueError('Historical manifest does not uniquely identify the reported failure')
    config=json.loads((root/'configs/acceptance/X.json').read_text())
    seed=train[0]['seed']
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(config['seed']+ord('X'))
    actor=portfolio.ACTORS['X']().cuda()
    learner=IndependentLearner('X',actor,config)
    import copy
    initial=copy.deepcopy(actor).eval()
    load_checkpoint(args.checkpoint,source_hash=source_fingerprint(root),config=config,learner=learner,
                    duals=WServiceDualController())
    H,report,rates,power,noise=physical.build_shared_radio(seed,config['active_cells'],'cuda:0')
    args.out.mkdir(parents=True,exist_ok=False)
    original_step=Phase4JointWorld.step
    original_feedback=Phase4PacketWorld._process_due_feedback
    with (args.out/'events.jsonl').open('x') as out:
        trace=sink.GrantTrace(out)
        def record(world,**kw):
            world.post_decode_observer=trace.decoded
            tr=original_step(world,**kw)
            trace.transition(tr,kw['decisions'],world.cells)
            return tr
        def feedback(packet,t):
            for u,proc in packet._pending.items():
                if proc.feedback_ready_tti==t and not proc.ready_retransmit:
                    trace.write('arrived_v2',cell=packet.origin_cell_id,ue=u,sent_tti=proc.last_attempt_tti,
                       due_tti=t,attempt=proc.attempts,ack=proc.decoded_private,
                       ranges=[asdict(r) for r in proc.manifest])
            return original_feedback(packet,t)
        Phase4JointWorld.step=record
        Phase4PacketWorld._process_due_feedback=feedback
        rows={}
        try:
            for name,model in [('SU_PF_reported',None),('initial',initial),('trained',actor.eval())]:
                trace.write('arm',arm=name,seed=seed,checkpoint=digest)
                common=dict(seed=seed,active_cells=config['active_cells'],packet_bytes=config['packet_bytes'],
                         H=H,report=report,rates=rates,power=power,noise=noise)
                torch.manual_seed(seed+777)
                if model is None:
                    row=physical.evaluate_policy(name=name,actor=None,serve_tail=True,align_grant_re=True,zero_prices=True,**common)
                else:
                    row=portfolio.evaluate_portfolio(arch='X',actor=model,greedy=True,
                            frozen_service_duals=torch.full((21,43),.1,dtype=torch.float64),**common)
                reference=next(r['metrics'] for r in manifest['rows'] if
                    r['policy']==name and r['mode']=='greedy' and r['seed']==seed)
                keys=('timely_bytes','offered_bytes','scheduled_user_rbg_assignments')
                rows[name]={k:row[k] for k in keys}
                if any(row[k]!=reference[k] for k in keys):
                    raise RuntimeError(f'Frozen replay mismatch for {name}: {rows[name]}')
        finally:
            Phase4JointWorld.step=original_step
            Phase4PacketWorld._process_due_feedback=original_feedback
    from summarize_phase4_grants import summarize
    with (args.out/'events.jsonl').open() as stream:
        forensic=summarize(stream)
    (args.out/'summary.json').write_text(json.dumps({'replayed':rows,'physical':forensic},indent=2)+'\n')


if __name__=='__main__':main()
