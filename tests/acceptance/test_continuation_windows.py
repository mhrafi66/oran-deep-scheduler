from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from oran_scheduler.rl.portfolio.native_window import WorldStream,window_gae
from oran_scheduler.rl.portfolio.native_schedule import MPOClock
from oran_scheduler.rl.portfolio.p_iteration import generate_iteration,balanced_batches
from oran_scheduler.rl.portfolio.p_scenario import PublicTape,Candidate
from oran_scheduler.rl.portfolio.p_planning import CausalBelief
from oran_scheduler.rl.portfolio.p_budget import label_root_indices
from oran_scheduler.rl.portfolio.p_calibration import summarize


def test_full_iteration_drives_actual_stream_and_teacher_without_live_future():
    """2048 completed mock barriers, real root scheduler and real 32/8/8 ranking."""
    stamps=[]
    p=NS(total=2051,arrivals=lambda seed,t:{})
    class World:
        def __init__(self):
            self.p,self.seed=p,889
            self.net=NS(_clock=0,states=None)
        def policy_step(self,arch,actor,*,recorder,**kwargs):
            t=self.net._clock
            self.net._clock+=1
            recorder.slots.append(({}, {}, {0:t}))
            recorder.reports[t+1]=(t,None,None,None)
            recorder.root_packets[0]=t+1
            stamps.append(t)
            return NS(physical_tti=t,terminated=False,cells={i:NS(reward_and_costs=(0.,)*44)
                for i in range(21)}),{},{}
    class Backend:
        calls=0
        def posterior(self,root,*,particles,seed):
            n=len(root.slots)
            assert root.root_packets[0]==n and max(root.reports)==n and particles==128
            return CausalBelief(n,n,torch.ones(128,1),torch.zeros(128),'causal_prior:mock')
        def proposals(self,root,student,*,focal_cell,count,seed):
            assert count==32
            root.duplicates=tuple(range(32))
            return tuple(Candidate(torch.full((8,2,9),i,dtype=torch.long),'fixture',i) for i in range(32))
        def evaluate_candidates(self,tape,belief,plans,*,seeds,horizon,**kwargs):
            assert horizon==16 and len(set(seeds))==8 and len(plans) in (32,8)
            self.calls+=1
            return torch.tensor([[p.index*.1+int(s%11)*.001 for s in seeds] for p in plans],dtype=torch.float64)
    w=World()
    stream=WorldStream(lambda ep:w,'P',frame=lambda states:0)
    def initialize(tape,w):
        tape.reports[0]=(None,None,None,None)
    with patch.object(PublicTape,'capture_start',initialize):
        window=stream.collect(None)
    assert stamps==list(range(2048))
    offsets,seeds,roots=zip(*window.labels)
    schedule=label_root_indices()
    backend=Backend()
    ref=torch.nn.Linear(1,1).requires_grad_(False)
    results=list(generate_iteration(roots,backend=backend,reference=ref,tail=ref,prices=torch.zeros(21,43),
        cells=21,version=0,dual_version=0,seed=213,live_seed=seeds,schedule=schedule,offsets=offsets))
    assert offsets==schedule and len(results)==128 and backend.calls==256
    assert [r.focal_cell for _,r in results]==[i%21 for i in range(128)]
    assert all(r.candidates[0].index==0 and r.validation_scores.shape==(8,8) for _,r in results)
    assert len({s for _,r in results for s in (*r.search_seeds,*r.validation_seeds)})==2048
    assert all(len(root.slots)==i and root.slots[-1][2][0]==i-1 for root,i in zip(roots,offsets))


def test_mpo_schedule_resume_and_no_future_entries():
    from dataclasses import asdict
    class Replay(list):
        capacity=8192
        def sample(self,size,generator):
            assert size==32
            return [self[-1]]*size
    class Trainer:
        def update(self,entries,duals):return entries[0]
    clock=MPOClock()
    replay=Replay()
    trainer=Trainer()
    for t in range(4096+31):assert not clock.append(t,replay,trainer,None,None)
    copy=MPOClock(**asdict(clock))
    assert copy.append(4127,replay,trainer,None,None)==[4127]*32
    copy.validate()
    copy.collected+=32
    with pytest.raises(ValueError):copy.validate()


def test_real_terminal_break_and_nonterminal_bootstrap():
    fb=torch.ones(3,21,44)
    values=torch.zeros_like(fb)
    y=window_gae(fb,values,[False,True,False],torch.full((21,44),9.),1.)
    assert y[:,0,0].tolist()==[2,1,10]
    with pytest.raises(ValueError):window_gae(fb,values,[False,False,True],torch.ones(21,44))


def test_no_constant_forecasts_or_coverage_selection():
    null=[(.5,False),(.5,True)]*8
    strong=[(.1,False),(.9,True)]*8
    for pairs,n in ((null,72),(strong,144)):
        assert not summarize([1.]*72,pairs,[(.1,False)]*6,expected_cqi=n)['passed']
    assert summarize([1.]*72,strong,[(.1,False)]*6,expected_cqi=72)['passed']


def test_balanced_retention_batches():
    groups=[[i]*n for i,n in enumerate((2,6,8,4))]
    draws=sum(list(balanced_batches(groups,torch.Generator().manual_seed(13),batch=5)),[])
    assert [draws.count(i) for i in range(4)]==[8]*4


def test_canonical_root_order_uses_stable_ue_identity():
    from oran_scheduler.rl.portfolio.p_candidates import canonical_actions
    from oran_scheduler.rl.portfolio.s_actor import FIRST
    groups=[set() for _ in range(18)]
    groups[FIRST[0]]={0,2}
    acts=canonical_actions(groups,'cpu',stable_ids=[17,2,4])
    assert acts[:2,0,0].tolist()==[3,1]


def test_incremental_filter_matches_full_evidence_and_never_scores_eliminated_lineages(monkeypatch):
    import numpy as np
    from oran_scheduler.rl.portfolio.p_filter import ParticleWeights
    from oran_scheduler.rl.portfolio import p_sequential_filter as mod
    from oran_scheduler.utils.event_rng import event_seed
    t=PublicTape({})
    t.reports[0]=(0,None,None,torch.ones(1,dtype=torch.bool))
    seed=804
    filt=mod.SequentialFilter(NS(),seed,t)
    prior=list(map(int,filt.weights.ids))
    best=prior[16]
    monkeypatch.setattr(filt,'radio',lambda particle:particle)
    monkeypatch.setattr(mod,'report_increment',lambda particle,n,obs:0. if particle==best else -80.)
    short=t.at_root()
    first=filt.advance(short)
    assert first.effective_sample_size()==pytest.approx(128)
    t.slots.append(({}, {}, {}))
    t.reports[1]=(1,None,None,torch.ones(1,dtype=torch.bool))
    assert filt.compatible(t,seed)
    final=filt.advance(t)
    assert torch.equal(final.particle_states,torch.full((128,1),best))
    assert filt.likelihood_calls==129
    assert not filt.compatible(short,seed)
    reference=ParticleWeights(prior)
    rng=np.random.default_rng(seed)
    inc=np.asarray([0. if v==best else -80. for v in prior])
    idx=reference.update(inc,rng,0)
    reference.update(inc[idx],rng,1)
    assert np.array_equal(final.particle_states[:,0].numpy(),reference.ids)
    assert np.array_equal(final.log_weights.numpy(),reference.logw)
