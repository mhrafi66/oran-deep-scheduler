"""Bounded real-Sionna participation, traffic and exact physical-time continuation."""
import argparse
from dataclasses import asdict
from pathlib import Path
import resource
import time

import torch
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.simulator.temporal_snapshot import save_block,load_block
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.repro_trace import digest


def protocol(stage):
    base=dict(active_cells=21,users=40,prbs=273,injection=8,deadline=8,ack_delay=2,
              report_age=1,report_period=2,arrival_probability=.35)
    if stage=='cpu-diagnostic':base.update(active_cells=1,users=4,prbs=18,injection=4,deadline=4)
    if stage=='full-clock-prefix':base.update(injection=4096,deadline=512,ack_delay=16)
    if stage=='528-drain':base.update(deadline=512,ack_delay=16)
    return TemporalProtocol(**base)


def verify_equal(left,right):
    for key in ('source','protocol','stage','device','clock','physics','closed','offered','links','channel_realizations'):
        if left[key]!=right[key]:raise ValueError(f'Physical continuation mismatch at {key}')


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=('cpu-diagnostic','fullband','full-clock-prefix','528-drain'))
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--save',type=Path)
    ap.add_argument('--steps',type=int,required=True,choices=range(1,65))
    ap.add_argument('--compare',type=Path)
    args=ap.parse_args()
    if args.out.exists() or (args.save and args.save.exists()):raise FileExistsError('Use a fresh output path')
    p=protocol(args.stage)
    device='cpu' if args.stage=='cpu-diagnostic' else 'cuda:0'
    if device!='cpu' and not torch.cuda.is_available():raise RuntimeError('Allocated CUDA required')
    sync=lambda: torch.cuda.synchronize() if device!='cpu' else None
    source=source_fingerprint(Path(__file__).resolve().parents[1])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    start=time.perf_counter()
    bootstrap(440971,'PF')
    if device!='cpu':torch.cuda.reset_peak_memory_stats()
    world=TemporalWorld(p,layout_seed=440971,cohort_seed=440997,prices=torch.zeros(21,43,dtype=torch.float64),
                        version=0,device=device)
    sync()
    construction=time.perf_counter()-start
    metrics=dict(physics=[],links=[],channel_realizations=0,offered=0,feedback=torch.zeros(21,44,dtype=torch.float64),
                 per_step=[],cold_seconds=[construction])
    if args.resume:
        metrics=load_block(args.resume,world,source)
        metrics['cold_seconds'].append(construction)
    t0=world.net._clock
    end=t0+args.steps
    if end>p.total or (end<p.total and not args.save) or (args.save and end==p.total):
        raise ValueError('Use exact segment length; save a checkpoint at each nonterminal boundary')
    links=set(metrics['links'])
    physics=metrics['physics']
    active=set()
    def observe(cell,plan,outcome,result,retries):
        for pos in result:
            global_id=plan.candidate_ues[pos]
            if global_id//p.users!=cell:raise ValueError('Unexpected serving cell')
            active.add(global_id)
    world.net.post_decode_observer=observe
    # Count distinct (receiver,absolute measurement TTI) by step, including report
    # publication and PHY. Cache evictions can require repeated actual calculations.
    queried=set()
    calculations=0
    def cir(u,t,*,dense=False):
        nonlocal calculations
        queried.add((u,t))
        if dense or (u,t) not in world.radio.cache:calculations+=1
        return original(u,t,dense=dense)
    original=world.radio._cir
    world.radio._cir=cir
    for t in range(t0,end):
        active.clear()
        queried.clear()
        calculations=0
        current=world.net.states
        if world.radio.report_key!=p.report_time(t):raise AssertionError('Wrong public measurement timestamp')
        counts=[e for s in current.values() for e in s.packets.arrived_feedback]
        if any(e.due_tti!=t or e.sent_tti>t-p.ack_delay for e in counts):raise AssertionError('Early HARQ')
        added=sum(e.packet_size_bytes if hasattr(e,'packet_size_bytes') else p.packet_bytes
                  for items in p.arrivals(world.seed,t).values() for e in items)
        sync()
        tick=time.perf_counter()
        tr,dec,_=world.policy_step('PF',None,greedy=True,record=False)
        sync()
        step_seconds=time.perf_counter()-tick
        links.update(active)
        row=torch.tensor([tr.cells[c].reward_and_costs for c in range(21)],dtype=torch.float64)
        metrics['feedback']+=row
        if t==0:
            metrics['feedback']+=torch.tensor([tr.cells[c].initialization_feedback for c in range(21)],dtype=torch.float64)
        metrics['offered']+=added
        actions=[(dec[c].queue_ue_by_candidate,dec[c].allocation.candidate_by_user_slot) for c in range(21)]
        physics.append(digest((t,actions,row,counts,sorted(active),world.radio.report_key,
                               world.radio.rates,world.radio.valid)))
        # Combine adjacent steps by physical TTI in the final distinct count.
        metrics['per_step'].append(dict(t=t,seconds=step_seconds,offered_bytes=added,
            selected=len(active),acks=sum(e.ack for e in counts),nacks=sum(not e.ack for e in counts),
            retry_feedback=sum(e.attempt>1 for e in counts),realized_pairs=sorted(queried),
            cir_calculations=calculations,rss_kib=int(Path('/proc/self/statm').read_text().split()[1])*__import__('os').sysconf('SC_PAGE_SIZE')//1024,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            allocated=torch.cuda.memory_allocated() if device!='cpu' else None,
            reserved=torch.cuda.memory_reserved() if device!='cpu' else None,
            peak_allocated=torch.cuda.max_memory_allocated() if device!='cpu' else None,
            peak_reserved=torch.cuda.max_memory_reserved() if device!='cpu' else None))
    metrics['links']=sorted(links)
    metrics['channel_realizations']=len({tuple(k) for r in metrics['per_step'] for k in r['realized_pairs']})
    closed=None
    if end==p.total:
        ledger=[x.world.closed for x in world.net.cells.values()]
        feedback=torch.tensor([(x.reward,*x.costs) for x in ledger],dtype=torch.float64)
        if not torch.allclose(feedback,metrics['feedback'],atol=1e-10,rtol=1e-9):raise AssertionError('43 costs/UE closure mismatch')
        offered,timely,failed=[sum(getattr(x,k) for x in ledger) for k in ('offered_bytes','timely_bytes','failed_bytes')]
        if metrics['offered']!=offered or offered!=timely+failed:raise AssertionError('Original offered demand mismatch')
        closed=dict(offered=offered,timely=timely,failed=failed,ledger_sha256=digest(ledger))
    if args.save:
        args.save.parent.mkdir(parents=True,exist_ok=True)
        save_block(args.save,world,source,metrics)
    participation=[sum(u//p.users==c for u in links) for c in range(p.active_cells)]
    report=dict(source=source,protocol=asdict(p),stage=args.stage,device=device,clock=end,closed=closed,
                links=metrics['links'],physics=physics,channel_realizations=metrics['channel_realizations'],
                offered=metrics['offered'],per_cell=participation,steps=metrics['per_step'],
                cold_seconds=metrics['cold_seconds'],segment_first_tti_seconds=metrics['per_step'][t0]['seconds'],
                segment_warm_tti_seconds=[r['seconds'] for r in metrics['per_step'][t0+1:end]],
                drain_ttis=p.deadline+p.ack_delay,full_campaign_authorized=False)
    if args.compare:
        import json
        verify_equal(json.loads(args.compare.read_text()),report)
        report['continuation_matched']=True
    qualified=(closed is not None and len(links)>42 and min(participation)>=2 and
               metrics['offered']>p.active_cells*p.users*p.packet_bytes and end>3)
    report['fullband_participation_pass']=qualified and device!='cpu'
    atomic_json(args.out,report)
    if closed and device!='cpu' and not qualified:raise SystemExit(2)


if __name__=='__main__':main()
