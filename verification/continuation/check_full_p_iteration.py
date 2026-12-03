"""Exercise the complete P iteration loop on 2,048 mock world barriers.

The scalar two-choice modules bound CPU cost. The real native S student is covered
separately by check_p_distillation.py. No calibration data or physical gain results.
"""
import json
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from oran_scheduler.rl.portfolio.native_window import WorldStream
from oran_scheduler.rl.portfolio.native_fit import update_window
from oran_scheduler.rl.portfolio.p_scenario import PublicTape,Candidate
from oran_scheduler.rl.portfolio.p_budget import label_root_indices
from oran_scheduler.rl.portfolio.p_planning import CausalBelief
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits=torch.nn.Parameter(torch.zeros(2))
    def forward(self,obs,actions=None):
        a=(torch.multinomial(self.logits.softmax(0),1).item() if actions is None else
           int(actions.flatten()[0]))
        trace=torch.zeros(8,2,9,dtype=torch.long)
        trace[0,0,0]=a
        return NS(actions=trace,logp=self.logits.log_softmax(0)[a],
                  categorical_logits=self.logits[None],legal_masks=torch.ones(1,2,dtype=torch.bool))


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base=torch.nn.Parameter(torch.zeros(21,44))
    def forward(self,frame):return self.base+frame*0.
    def loss(self,pred,target,frame):return (pred-target).square().mean()


class Backend:
    def __init__(self,p,*args):
        self.p=p
        self.diagnostics=[]
        self.filter=NS(layout_calls=0,likelihood_calls=0)
        self.prefix_cache=NS(hits=0)
        self.scenario_ttis=self.replayed_history_ttis=self.reconstruction_calls=0
        self.scenario_evaluation_calls=self.confirmed_header_ttis=self.unresolved_phy_ttis=0
        self.branch_restores=self.prefix_seconds=self.rollout_seconds=0
    def posterior(self,r,**kw):
        assert max(r.reports)==len(r.slots)
        return CausalBelief(len(r.slots),0,torch.ones(128,1),torch.zeros(128),'causal_prior:fixture')
    def proposals(self,r,pi,**kw):
        zero=torch.zeros(8,2,9,dtype=torch.long)
        one=zero.clone()
        one[0,0,0]=1
        r.duplicates=tuple(i%2 for i in range(32))
        return tuple(Candidate(one if i%2 else zero,'controlled',i) for i in range(32))
    def evaluate_candidates(self,tape,belief,plans,*,seeds,**kw):
        return torch.tensor([[float(c.actions.flatten()[0])]*len(seeds) for c in plans],dtype=torch.float64)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    p=TemporalProtocol(active_cells=1,users=2,injection=4096,deadline=512,ack_delay=16)
    world=NS(seed=57,p=p,net=NS(_clock=0,states=None))
    def step(arch,actor,*,recorder,**kw):
        t=world.net._clock
        world.net._clock+=1
        recorder.slots.append(({}, {}, {}))
        recorder.reports[t+1]=(None,None,None,None)
        recorder.observations={0:torch.tensor(t+1.)}
        cell=NS(reward_and_costs=(.00001,)+(0.,)*43)
        return NS(physical_tti=t,terminated=False,cells={i:cell for i in range(21)}),{},{}
    world.policy_step=step
    stream=WorldStream(lambda ep:world,'P',frame=lambda _:torch.tensor(0.))
    def start(tape,world):
        tape.reports[0]=(None,None,None,None)
        tape.observations={0:torch.tensor(0.)}
    pi=Actor()
    v=Critic()
    learner=NS(architecture='P',actor=pi,critic=v,config={'active_cells':1,'temporal':vars(p),'seed':302},
        version=0,world_ttis=0,label_version=0,p_alpha=1.,p_labels=[],
        replay_generator=torch.Generator().manual_seed(793),
        optimizers={'actor':torch.optim.Adam(pi.parameters(),lr=1.e-4),
                    'critic':torch.optim.Adam(v.parameters(),lr=2.e-4)})
    with patch.object(PublicTape,'capture_start',start),patch('oran_scheduler.rl.portfolio.p_fit.PhysicalScenarioBackend',Backend):
        window=stream.collect(pi)
        result=update_window(learner,window,torch.full((21,43),.1),0)
    roots=[r['root_tti'] for r in result['label_roots']]
    assert roots==list(label_root_indices()) and len(learner.p_labels[0])==128
    assert learner.world_ttis==2048 and len(result['actor'])==8 and len(result['critic'])==256
    assert all(x['accepted'] for x in result['actor']) and pi.logits[1]>pi.logits[0]
    print(json.dumps(dict(source=source_fingerprint('.'),controlled_fixture=True,world_ttis=learner.world_ttis,
        label_offsets=roots,retained_labels=len(learner.p_labels[0]),actor_minibatches=len(result['actor']),
        critic_minibatches=len(result['critic']),preferred_plan_probability_before=.5,
        preferred_plan_probability_after=float(pi.logits.detach().softmax(0)[1])),indent=2))


if __name__=='__main__':main()
