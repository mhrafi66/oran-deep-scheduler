"""Held-out forecast versus realized 16-slot returns, after calibration and student fitting."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import torch
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,validate_config,source_fingerprint
from oran_scheduler.rl.portfolio.checkpoint_v2 import load_checkpoint
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.p_scenario import PublicTape,PhysicalScenarioBackend
from oran_scheduler.rl.portfolio.p_training import plan_label
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.event_rng import event_seed


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('config','checkpoint','calibration','out'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--episodes',type=int,default=2,choices=range(2,9))
    ap.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS','1')));torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    config=validate_config(json.loads(args.config.read_text()))
    if config['architecture']!='P' or config['mode']!='acceptance':raise ValueError('Bounded P only')
    config['calibration_sha256']=hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    from oran_scheduler.utils.physical_rng import bootstrap
    bootstrap(config['seed'], 'P')
    device=args.device;actor=PCausalStudent().to(device);learner=IndependentLearner('P',actor,config)
    fingerprint=source_fingerprint(Path.cwd())
    controller=WServiceDualController()
    load_checkpoint(args.checkpoint,source_hash=fingerprint,config=config,learner=learner,duals=controller)
    actor.eval().requires_grad_(False);critic=learner.critic.eval().requires_grad_(False)
    p=TemporalProtocol(**config['temporal'])
    prices=controller.snapshot()
    version=controller.version
    warm=copy.deepcopy(actor)
    warm.load_state_dict(learner.teacher_initial)
    from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
    results=[]
    for episode in range(args.episodes):
        seed=event_seed(config['seed'],'P-unseen-realized-audit',episode)%(2**31-1)
        live=TemporalWorld(p,layout_seed=seed,cohort_seed=seed,prices=prices,version=version,device=device)
        tape=PublicTape(p.arrivals(seed,0));tape.capture_start(live)
        while len(tape.slots)<p.report_age or int(tape.observations[0].eligible.sum())<2:
            if len(tape.slots)>=p.injection:raise ValueError('No informative held-out root')
            live.policy_step('P',actor,greedy=False,record=False,recorder=tape)
        backend=PhysicalScenarioBackend(p,device,prices,version)
        label=plan_label(backend=backend,public_history=tape,student=actor,frozen_value=critic,duals=prices,
             focal_cell=0,root_seed=event_seed(config['seed'],'P-audit-planning'),live_seed=seed,iteration=0,
             dual_version=version,student_version=learner.version)
        predicted=label.validation_scores.mean(-1).tolist()
        # The teacher sees only the tape. Evaluate each finalized plan in a fresh
        # matched real environment, using the actual seed only AFTER label selection.
        actual=[]
        for candidate in label.candidates:
            world=TemporalWorld(p,layout_seed=seed,cohort_seed=seed,prices=prices,version=version,device=device)
            for t,(decisions,tx,arrivals) in enumerate(tape.slots):
                for c in range(p.active_cells):world.policy_inputs(c)
                world.net.step(decisions=decisions,transmissions=tx,current_h_freq=world.radio.frame(t),
                               next_arrivals=arrivals)
            if any(world.net.states[c].packets!=snapshot for c,snapshot in tape.root_packets.items()):
                raise RuntimeError('Unconditioned replay failed to recover the held-out factual prefix')
            actual.append(backend.rollout(world,tape,candidate,actor,critic,prices,16,event_seed(seed,'audit-continuation')))
        chosen=max(range(8),key=lambda k:predicted[k])
        deployed={}
        for mode,greedy in (('greedy',True),('sampled',False)):
            for name,policy in (('warm',warm),('fitted',actor)):
                row,_=collect_temporal('P',policy,p,layout_seed=seed,cohort_seed=seed,prices=prices,
                                 version=version,device=device,greedy=greedy,record=False)
                deployed[mode+'_'+name]=row
        results.append(dict(heldout_seed=seed,root_tti=len(tape.slots),prediction=predicted,
            realization=actual,baseline_index=0,predicted_best_index=chosen,
            predicted_gain=predicted[chosen]-predicted[0],realized_gain=actual[chosen]-actual[0],
            finalist_ids=[c.index for c in label.candidates],student_transfer=deployed))
    atomic_json(args.out,dict(source_sha256=fingerprint,episodes=results,dual_version=version,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        qualification='Independent matched physical episodes. Report paired teacher gain and warm-to-fitted transfer separately.'))


if __name__=='__main__':main()
