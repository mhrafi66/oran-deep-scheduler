"""Bounded held-out prequential P.6 test. Exits 2 on weak/insufficient evidence."""
import argparse
import copy
import json
from pathlib import Path
import torch
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint,validate_config
from oran_scheduler.rl.portfolio.checkpoint_v2 import runtime_contract
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.p_scenario import PublicTape,PhysicalScenarioBackend
from oran_scheduler.rl.portfolio.p_calibration import evaluate_episodes
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.event_rng import event_seed


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--config',type=Path,default=Path('configs/temporal/P.json'))
    ap.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    ap.add_argument('--episodes',type=int,default=4,choices=range(1,9))
    ap.add_argument('--boundaries',type=int,default=5,choices=range(1,9))
    ap.add_argument('--episode-offset',type=int,default=0,choices=range(8))
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if args.device=='cuda:0' and not torch.cuda.is_available():raise RuntimeError('CUDA allocation required')
    torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS','1')))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    fingerprint=source_fingerprint(Path(__file__).resolve().parents[1])
    config=validate_config(json.loads(args.config.read_text()))
    p=TemporalProtocol(**config['temporal'])
    from oran_scheduler.utils.physical_rng import bootstrap
    bootstrap(config['seed'], 'P')
    from oran_scheduler.rl.portfolio.network_models import initialize_phase4
    student=PCausalStudent().to(args.device)
    initialize_phase4(student)
    student.eval().requires_grad_(False)
    duals=torch.full((21,43),.1,dtype=torch.float64)
    backend=PhysicalScenarioBackend(p,args.device,duals)
    episodes=[]
    for episode in range(args.episode_offset,args.episode_offset+args.episodes):
        cqi=[];acks=[];missing=[];rows=[];expected_cqi=0
        seed=event_seed(config['seed'],'p-calibration-holdout',episode)%(2**31-1)
        live=TemporalWorld(p,layout_seed=seed,cohort_seed=seed,prices=duals,version=0,device=args.device)
        tape=PublicTape(p.arrivals(seed,0))
        tape.capture_start(live)
        for t in range(min(args.boundaries,p.total-1)):
            # Preserve only time-t public evidence before the next event arrives.
            before=tape.at_root()
            belief=backend.posterior(before,particles=128,seed=event_seed(config['seed'],'independent-filter',episode))
            tr,_,_=live.policy_step('P',student,greedy=False,record=False,recorder=tape)
            decisions,txs,_=tape.slots[-1]
            # Only the submitted decisions/plans cross into forecasting. The
            # next observation is compared here after the predictions return.
            predictions,feedback=backend.forecast(before,belief,decisions,txs,event_seed(config['seed'],'independent-forecast',episode,t))
            if tape.reports[t+1][0]!=before.reports[t][0]:
                observed=live.radio.valid.cpu()
                expected_cqi+=int(observed.sum())*18
                for u,seen in enumerate(observed.tolist()):
                    missing.append((sum(not bool(mask[u]) for _,mask in predictions)/len(predictions),not seen))
                    received=[rates[u] for rates,mask in predictions if mask[u]]
                    if seen and received:
                        cqi.extend((torch.stack(received).mean(0)-live.radio.rates[u].cpu()*15/8).tolist())
            for c,s in tr.cells.items():
                for e in s.next_state.packets.arrived_feedback:
                    k=c,e.ue,e.sent_tti
                    if not all(k in f for f in feedback):
                        raise RuntimeError('Forecasted and observed HARQ identities differ')
                    acks.append((sum(f[k] for f in feedback)/len(feedback),e.ack))
            rows.append(dict(seed=seed,t=t,ess=backend.diagnostics[-1]))
            print('FORECAST',episode,t,'ACK pairs',len(acks),flush=True)
        episodes.append(dict(seed=seed,episode=episode,expected_cqi=expected_cqi,cqi_errors=cqi,
                             ack_pairs=acks,missing_pairs=missing,details=rows))
    result=evaluate_episodes(episodes)
    atomic_json(args.out,dict(**result,source_sha256=fingerprint,config=config,
               runtime=runtime_contract(),device=args.device))
    if args.episodes>1 and not result['passed']:raise SystemExit(2)


if __name__=='__main__':main()
