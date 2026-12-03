"""Diagnostic only. Real causal student traces and P2/critic updates, artificial score table.

Produces no calibration certificate or fitted checkpoint. Run from the source root
with PYTHONPATH=src:scripts and a bounded CPU PyTorch/Sionna environment.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import copy
import json
import torch
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.native_fit import update_window
from oran_scheduler.rl.portfolio.native_window import WorldStream
from oran_scheduler.rl.portfolio.p_scenario import Candidate
from oran_scheduler.rl.portfolio.p_candidates import canonical_actions
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent,CausalBelief
from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.repro_trace import digest


class FixedScores:
    def __init__(self,p,*args):
        self.p=p
        self.filter=SimpleNamespace(layout_calls=0,likelihood_calls=0)
        self.prefix_cache=SimpleNamespace(hits=0)
        self.diagnostics=[]
        self.scenario_ttis=self.replayed_history_ttis=self.reconstruction_calls=0
        self.scenario_evaluation_calls=self.confirmed_header_ttis=self.unresolved_phy_ttis=0
        self.branch_restores=self.prefix_seconds=self.rollout_seconds=0

    def posterior(self,root,**kw):
        n=len(root.slots)
        return CausalBelief(n,0,torch.ones(128,1),torch.zeros(128),'causal_prior:unit-test')

    def proposals(self,root,student,*,focal_cell,**kw):
        obs=root.observations[focal_cell]
        empty=[set() for _ in range(18)]
        alternate=[set() for _ in range(18)]
        legal=torch.where(obs.ue_valid & obs.eligible)[0].tolist()
        bands=torch.where(obs.rbg[:,2]>.5)[0].tolist()
        if legal and bands:alternate[bands[0]].add(legal[0])
        acts=[canonical_actions(groups,'cpu',obs.candidate_ids) for groups in (empty,alternate)]
        root.duplicates=tuple(i%2 if legal and bands else 0 for i in range(32))
        return tuple(Candidate(acts[i%2],'fixture',i) for i in range(32))

    def evaluate_candidates(self,tape,belief,plans,*,seeds,**kwargs):
        return torch.tensor([[float(c.actions.count_nonzero())]*len(seeds) for c in plans],dtype=torch.float64)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bootstrap(813,'P')
    c=json.loads(Path('configs/temporal/P.json').read_text())
    c['temporal'].update(report_age=0,arrival_probability=1.)
    p=TemporalProtocol(**c['temporal'])
    lam=torch.full((21,43),.1,dtype=torch.float64)
    learner=IndependentLearner('P',PCausalStudent(),c)
    stream=WorldStream(lambda idx:TemporalWorld(p,layout_seed=58,cohort_seed=108+idx,
        prices=lam,version=0,device='cpu'),'P')
    w=stream.collect(learner.actor,steps=2,label_count=2)
    initial=digest(learner.actor.state_dict())
    with patch('oran_scheduler.rl.portfolio.p_fit.PhysicalScenarioBackend',FixedScores):
        result=update_window(learner,w,lam,0)
    assert len(learner.p_labels)==1 and len(learner.p_labels[0])==2
    assert len(result['actor'])==2 and all(r['accepted'] for r in result['actor'])
    assert len(result['critic'])==4 and all(r['changed_parameter_tensors']>0 for r in result['critic'])
    assert digest(learner.actor.state_dict())!=initial
    assert learner.p_labels[0][0]['scores'].max()>learner.p_labels[0][0]['scores'].min()
    print(json.dumps(dict(source=source_fingerprint('.'),physical_teacher=False,
        roots=[r['root_tti'] for r in result['label_roots']],actor=result['actor'],
        critic=result['critic'],retained_iterations=len(learner.p_labels)),indent=2))


if __name__=='__main__':main()
