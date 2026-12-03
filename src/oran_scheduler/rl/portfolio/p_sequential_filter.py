"""Sequential causal importance filter using only published reports and arrived ACKs.

A frozen transmitted beam and its public retry MCS determine the error law for
an observed reply. The sign of a still-pending reply never enters a likelihood.
"""
from collections import defaultdict,OrderedDict
from dataclasses import replace
import numpy as np
import torch

from .p_filter import ParticleWeights,feedback_log_likelihood,report_log_likelihood
from .p_planning import CausalBelief
from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
from oran_scheduler.simulator.phase4_causal_phy import finalize_causal_whole_grant_links
from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
from oran_scheduler.utils.event_rng import event_seed
from oran_scheduler.utils.physical_rng import isolated_channel_rng


def report_increment(radio,t,observed):
    _,actual,rates,valid=observed
    radio.publish(t)
    obs=actual.precoder_directions[0,valid]
    pred=radio.report.precoder_directions[0,valid]
    ri=actual.recommended_rank[0,valid]
    rj=radio.report.recommended_rank[0,valid]
    overlap=torch.einsum('ubix,ubjx->ubij',obs.conj(),pred).abs().square()
    layers=torch.arange(2,device=ri.device)
    mask=(layers[None,:]<ri[:,None])[:,None,:,None] & (layers[None,:]<rj[:,None])[:,None,None,:]
    chord=(1-(overlap*mask).sum((-1,-2))/torch.minimum(ri,rj)[:,None]).clamp(0,1)
    return report_log_likelihood((rates[valid]*15/8).round().cpu().numpy(),
        (radio.rates[valid]*15/8).round().cpu().numpy(),ri.cpu().numpy(),rj.cpu().numpy(),chord.cpu().numpy())


class SequentialFilter:
    def __init__(self,backend,seed,tape):
        self.backend=backend
        self.seed=seed
        self.initial=tape.reports[0]
        self.anchor=None
        prior=[event_seed(seed,'physical-prior',i)%(2**31-1) for i in range(128)]
        self.weights=ParticleWeights(prior)
        self.scenarios={particle:event_seed(seed,'conditional-past',i)%(2**31-1)
                        for i,particle in enumerate(prior)}
        self.rng=np.random.default_rng(seed)
        self.last=-1
        self.measured=None
        self.radios=OrderedDict()
        self.layout_calls=0
        self.likelihood_calls=0

    def compatible(self,tape,seed):
        return (seed==self.seed and tape.reports[0] is self.initial and len(tape.slots)>=self.last
                and (self.last<1 or tape.slots[self.last-1] is self.anchor))

    def radio(self,particle):
        if particle not in self.radios:
            if len(self.radios)>=2:self.radios.popitem(last=False)
            self.radios[particle]=TemporalRadio(replace(self.backend.p,missing=0.),particle,self.backend.device)
            self.layout_calls+=1
        self.radios.move_to_end(particle)
        return self.radios[particle]

    def ack_increment(self,tape,radio,particle,events):
        by_slot=defaultdict(list)
        for event in events:by_slot[event.sent_tti].append(event)
        total=0.
        for sent,replies in by_slot.items():
            decisions,plans,_=tape.slots[sent]
            decode=self.backend.prefix_cache.decoder(tape,particle)
            received=decode(transmissions=plans,current_h_freq=radio.frame(sent),physical_tti=sent)
            by_cell=defaultdict(list)
            for event in replies:by_cell[event.cell].append(event)
            for cell,rows in by_cell.items():
                decision=decisions[cell]
                forced={decision.queue_ue_by_candidate.index(r.ue_index):r.mcs_index
                        for r in tape.retries[sent][cell] if r.ue_index in decision.queue_ue_by_candidate}
                scenario=self.scenarios[particle]
                link_seed=event_seed(scenario,'link-abstraction',cell,sent)%(2**31-1)
                with isolated_channel_rng(self.backend.device,link_seed):
                    links=finalize_causal_whole_grant_links(plan=plans[cell],outcome=received[cell],
                        config=LinkAdaptationConfig(device=radio.device),forced_mcs_by_candidate=forced,
                        grant_data_re_per_prb=156)
                for event in rows:
                    pos=decision.queue_ue_by_candidate.index(event.ue)
                    total+=feedback_log_likelihood(links[pos].tbler,event.ack)
        return total

    def advance(self,tape):
        root=len(tape.slots)
        by_due=defaultdict(list)
        for e in tape.feedback.values():
            if e.due_tti>root:raise ValueError('Future feedback in public tape')
            if e.due_tti>self.last:by_due[e.due_tti].append(e)
        for t in range(self.last+1,root+1):
            observed=tape.reports[t]
            key,_,_,valid=observed
            measure=key is not None and key!=self.measured and bool(valid.any())
            evidence={}
            for particle in map(int,self.weights.ids):
                if particle in evidence:continue
                ll=0.
                if measure or by_due[t]:
                    radio=self.radio(particle)
                    self.likelihood_calls+=1
                    if by_due[t]:ll=self.ack_increment(tape,radio,particle,by_due[t])
                    if measure:ll+=report_increment(radio,t,observed)
                evidence[particle]=ll
            self.weights.update(np.asarray([evidence[int(i)] for i in self.weights.ids]),self.rng,t)
            if measure:self.measured=key
        self.last=root
        self.anchor=tape.slots[-1] if root else None
        return CausalBelief(root,tape.reports[root][0] or 0,torch.tensor(self.weights.ids.copy())[:,None],
            torch.tensor(self.weights.logw.copy()),'causal_prior:independent-uma-public-prefix')
