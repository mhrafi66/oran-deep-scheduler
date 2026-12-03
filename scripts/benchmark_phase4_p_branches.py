"""Compare independently reconstructed real-Sionna continuations against reused hypotheses."""
import argparse
from pathlib import Path
import time
import torch
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint
from oran_scheduler.rl.portfolio.p_planning import CausalBelief,PCausalStudent
from oran_scheduler.rl.portfolio.p_scenario import Candidate,PhysicalScenarioBackend,PublicTape
from oran_scheduler.rl.portfolio.network_models import FullPoolNetworkValue
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.repro_trace import digest
from oran_scheduler.utils.physical_rng import bootstrap,capture_rng


@torch.no_grad()
def benchmark(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bootstrap(907,'P')
    p=TemporalProtocol(active_cells=1,users=4,injection=3,deadline=6,arrival_probability=1.,ack_delay=2,report_age=1,report_period=2)
    prices=torch.full((21,43),.1,dtype=torch.float64)
    student=PCausalStudent().to(device).eval().requires_grad_(False)
    critic=FullPoolNetworkValue(conditioned=False).to(device).eval().requires_grad_(False)
    live=TemporalWorld(p,layout_seed=131,cohort_seed=133,prices=prices,version=0,device=device)
    tape=PublicTape(p.arrivals(133,0))
    live.policy_step('PF',None,greedy=True,record=False,recorder=tape)
    live.policy_step('PF',None,greedy=True,record=False,recorder=tape)
    tape=tape.at_root()
    seeds=(317,709)
    # Fixed distribution deliberately selects the same independent particle so
    # the test exercises SINR reuse across *different* private scenario draws.
    belief=CausalBelief(2,0,torch.full((128,1),919),torch.zeros(128),'causal_prior:fixture')
    class Traced(PhysicalScenarioBackend):
        def rollout(self,world,tape,candidate,student,frozen_value,duals,horizon,scenario_seed):
            records=[]
            step=world.policy_step
            def checked(*args,**kwargs):
                tr,decisions,traces=step(*args,**kwargs)
                records.append(digest((decisions,[r.reward_and_costs for r in tr.cells.values()],
                    [r.next_state.packets if r.next_state else None for r in tr.cells.values()],
                    world.radio.rates,world.radio.valid)))
                return tr,decisions,traces
            world.policy_step=checked
            try:
                score=super().rollout(world,tape,candidate,student,frozen_value,duals,horizon,scenario_seed)
            finally:world.policy_step=step
            self.traces[candidate.index,scenario_seed]=records
            return score
    def setup():
        backend=Traced(p,device,prices)
        backend.focal=0
        backend.root_seed=41
        backend.traces={}
        return backend
    cold=setup()
    cold.prefix_cache.limit=0
    plans=cold.proposals(tape,student,focal_cell=0,count=32,seed=41)
    first=plans[0]
    second=next(plan for plan in plans if not torch.equal(plan.actions,first.actions))
    plans=[first,second]
    args=dict(student=student,frozen_value=critic,duals=prices,horizon=16)
    start=time.perf_counter()
    reference=[[cold.evaluate(tape,belief,c,scenario_seed=s,**args) for s in seeds] for c in plans]
    cold_seconds=time.perf_counter()-start
    tests=[]
    for reverse in (False,True):
        new=setup()
        before=digest(capture_rng())
        cs=plans[::-1] if reverse else plans
        ss=seeds[::-1] if reverse else seeds
        start=time.perf_counter()
        scores=new.evaluate_candidates(tape,belief,cs,seeds=ss,**args)
        seconds=time.perf_counter()-start
        if reverse:scores=scores.flip((0,1))
        if scores.tolist()!=reference or new.traces!=cold.traces or before!=digest(capture_rng()):
            raise AssertionError('Physical traces, scores or outer RNG differ across execution orders')
        tests.append(dict(reversed=reverse,seconds=seconds,restores=new.branch_restores,confirmed_header_ttis=new.confirmed_header_ttis,
            reconstructions=new.reconstruction_calls,sinr_hits=new.prefix_cache.hits,
            matched_decision_boundaries=sum(map(len,new.traces.values()))))
    return dict(source=source_fingerprint(Path(__file__).resolve().parents[1]),device=device,
        reference_seconds=cold_seconds,reference_reconstructions=cold.reconstruction_calls,scores=reference,
        results=tests,root_tti=len(tape.slots),qualification='Physical branching regression; fixed test belief, no calibration claim')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=('cpu','cuda:0'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    atomic_json(args.out,benchmark(args.device))
