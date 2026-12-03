"""Tiny public-history P rollout and common active-cell physical regressions."""
import torch
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.p_scenario import PhysicalScenarioBackend, PublicTape
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld, collect_temporal
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap, capture_rng
from oran_scheduler.utils.repro_trace import digest


@torch.no_grad()
def test_p_branch_order_on_reconstructed_public_world():
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    p = TemporalProtocol(active_cells=2,users=2,injection=2,deadline=2,ack_delay=1,report_age=1)
    bootstrap(117, 'P')
    actor = PCausalStudent().to(dev).eval()
    prices=torch.full((21,43),.1,dtype=torch.float64)
    world=TemporalWorld(p,layout_seed=66,cohort_seed=77,prices=prices,version=0,device=dev)
    tape=PublicTape(p.arrivals(77,0))
    tape.capture_start(world)
    world.policy_step('P',actor,greedy=False,record=False,recorder=tape)
    backend=PhysicalScenarioBackend(p,dev,prices)
    candidates=backend.proposals(tape,actor,focal_cell=0,count=32,seed=939)
    assert len(candidates)==32
    before=digest(capture_rng())
    # A complete tiny terminal suffix exercises actual physical rewards and ACKs.
    def run(candidate):
        branch,_=backend._reconstruct(tape,101,309)
        steps=[]
        branch.net.post_decode_observer=lambda c,tx,rx,links,retries: steps.append(digest((tx,rx,links)))
        score=backend.rollout(branch,tape,candidate,actor,None,prices,16,807)
        return score,steps
    a,b=candidates[0],candidates[-1]
    left=[run(a),run(b)]
    assert left==list(reversed([run(b),run(a)]))
    assert any(v[1] for v in left)
    assert digest(capture_rng())==before


@torch.no_grad()
def test_common_21_active_cell_packet_closure_on_available_device():
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    bootstrap(314, 'R')
    p = TemporalProtocol(active_cells=21,users=1,injection=1,deadline=1,ack_delay=1)
    active=set()
    class Observer:
        def decoded(self,c,tx,outcome,links,retries):
            if links:active.add(c)
        def transition(self,*args):pass
    row,_=collect_temporal('PF',None,p,layout_seed=552,cohort_seed=661,prices=torch.zeros(21,43),
                           device=dev,record=False,trace=Observer())
    assert active==set(range(21))
    assert row['offered_bytes']==21*p.packet_bytes==row['timely_bytes']+row['failed_bytes']
