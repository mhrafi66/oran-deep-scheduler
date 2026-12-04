"""Reconstruct independent Sionna scenario worlds from public evidence only.

A tape holds the transmitter's own frozen plans, reports, original offered
arrivals and receiver messages that have ALREADY arrived at the label root.
The live channel, pending decode bits, simulator, and live RNG are never stored.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.utils.event_rng import event_seed
from .p_filter import ParticleWeights,report_log_likelihood,feedback_log_likelihood
from .p_planning import CausalBelief
from .network_models import capture_public_frame
from .temporal_collection import TemporalWorld
from .s_actor import FIRST,SECOND
from .p_candidates import root_candidates


class PublicTape:
    def __init__(self, initial_arrivals):
        self.initial_arrivals=initial_arrivals
        self.slots=[]
        self.reports={}
        self.feedback={}
        self.retries={}
        self.grant_headers={}
        self.root_packets={}
        self.observations={}
        self.duplicates=()

    def at_root(self):
        """Detach prefix containers before recording any later observation."""
        root = PublicTape(self.initial_arrivals)
        root.slots = self.slots.copy()
        for name in ("reports", "feedback", "retries", "grant_headers", "root_packets", "observations"):
            setattr(root, name, getattr(self, name).copy())
        return root

    def capture_start(self,world):
        radio=world.radio
        t=world.net.states[0].tti_index
        self.retries[t]={c:s.retry_reservations for c,s in world.net.states.items()}
        self.reports.setdefault(t,(radio.report_key,radio.report,radio.rates,radio.valid,radio.interference))
        self.root_packets={c:s.packets for c,s in world.net.states.items()}
        self.observations={}
        for c in range(world.p.active_cells):
            state,_,ranking=world.policy_inputs(c)
            ids=shortlist_with_required_retries(state,ranking)
            self.observations[c]=from_phase4(state.tensors,ids).to(world.device)

    def record_headers(self,t,headers):
        if t!=len(self.slots):raise ValueError("Misaligned public grant journal")
        self.grant_headers[t]=headers

    def append(self,tr,decisions,txs,arrivals,world):
        if tr.terminated:
            raise ValueError('A terminal state cannot be a P label root')
        self.slots.append((dict(decisions),dict(txs),dict(arrivals)))
        for c,step in tr.cells.items():
            for e in step.next_state.packets.arrived_feedback:
                self.feedback[c,e.ue,e.sent_tti]=e
        self.capture_start(world)


@dataclass(frozen=True)
class Candidate:
    actions: torch.Tensor
    origin: str
    index: int


class PhysicalScenarioBackend:
    def __init__(self, protocol,device,duals,version=0):
        self.p,self.device,self.prices,self.version=protocol,device,duals,version
        from .p_reuse import PrefixSINRCache
        self.prefix_cache=PrefixSINRCache()
        self.diagnostics=[]
        self.scenario_ttis=0
        self.branch_restores=0
        self.prefix_seconds=0.0
        self.rollout_seconds=0.0
        # Count physical-prefix reconstruction, which historically was omitted
        # from P compute reports even though every teacher scenario repeats it.
        self.replayed_history_ttis=0
        self.confirmed_header_ttis=0
        self.unresolved_phy_ttis=0
        self.reconstruction_calls=0
        self.posterior_particle_calls=0
        self.scenario_evaluation_calls=0

    def _reconstruct(self,tape,particle,scenario,*,confirmed_shortcut=False):
        self.reconstruction_calls += 1
        world=TemporalWorld(self.p,layout_seed=int(particle),cohort_seed=int(scenario),prices=self.prices,
                            version=self.version,device=self.device,public_prefix=tape)
        world.net._prefix_decoder=self.prefix_cache.decoder(tape,int(particle))
        log_likelihood=np.zeros(len(tape.slots)+1)
        def condition(c,u,t,p,draw):
            event=tape.feedback.get((c,u,t))
            if event is None:
                return draw
            if not confirmed_shortcut:
                log_likelihood[event.due_tti]+=feedback_log_likelihood(p,event.ack)
            return event.ack
        for x in world.net.cells.values():
            x.world.packet_world._scenario_conditioner=condition
        for t,(decisions,tx,arrivals) in enumerate(tape.slots):
            self.replayed_history_ttis += 1
            for c in range(self.p.active_cells):
                world.policy_inputs(c)
            if confirmed_shortcut and t+self.p.ack_delay<=len(tape.slots) and t in tape.grant_headers:
                # Every nonempty attempt at this TTI has already reported. Its
                # conditional decode is fixed; no private probability is needed.
                # For silent/empty grants there is no pending payload to resolve.
                from oran_scheduler.simulator.service_aware_nr_grants import WholeGrantLink
                headers=tape.grant_headers[t]
                if set(headers)!=set(world.net.cells):raise ValueError('Incomplete public grant journal')
                links={c:{k:WholeGrantLink(candidate_index=i,assigned_rbgs=b,mcs_index=m,
                            num_layers=n,tbler=0.) for k,(i,b,m,n) in hs.items()} for c,hs in headers.items()}
                tr=world.net._commit_links(t,set(world.net.cells),sorted(world.net.cells),decisions,arrivals,{},links)
                self.confirmed_header_ttis+=1
            else:
                tr=world.net.step(decisions=decisions,transmissions=tx,current_h_freq=world.radio.frame(t),next_arrivals=arrivals)
                self.unresolved_phy_ttis+=1
            if confirmed_shortcut:
                for c,row in tr.cells.items():
                    for e in row.next_state.packets.arrived_feedback:
                        observed=tape.feedback.get((c,e.ue,e.sent_tti))
                        if observed is None or (e.ack,e.ranges,e.attempt,e.due_tti)!=(
                                observed.ack,observed.ranges,observed.attempt,observed.due_tti):
                            raise ValueError('Hypothesis prefix ACK/manifest mismatch')
        for c,s in world.net.states.items():
            expected=tape.root_packets[c]
            if (s.packets.flows,s.packets.harq)!=(expected.flows,expected.harq):
                raise ValueError('Hypothesis failed to reconstruct observed public queues/HARQ')
            world.net.cells[c].world.packet_world._scenario_conditioner=None
        # The current published cache persists until the next publication.
        world.net._prefix_decoder=None
        world.radio.public_override=None
        # The sampled latent channel persists. Report delivery and measurement
        # error at NEW publications are exogenous innovations, independent per
        # scenario. The cached last publication remains common at the root.
        world.radio.report_seed=event_seed(int(scenario),'future-reports')
        from oran_scheduler.simulator.phase4_temporal_protocol import PosteriorTraffic
        world.arrivals=PosteriorTraffic(self.p,tape.slots,particle,scenario)
        return world,log_likelihood

    @torch.no_grad()
    def posterior(self,public_history,*,particles,seed):
        from .p_sequential_filter import SequentialFilter
        if not isinstance(public_history,PublicTape) or particles!=128:
            raise ValueError('Expected a public history and 128 particles')
        filt=getattr(self,'filter',None)
        if filt is None or not filt.compatible(public_history,seed):
            filt=self.filter=SequentialFilter(self,seed,public_history)
        result=filt.advance(public_history)
        self.diagnostics=list(filt.weights.diagnostics)
        return result

    @torch.no_grad()
    def posterior_replay_reference(self,public_history,*,particles,seed):
        tape=public_history
        if not isinstance(tape,PublicTape) or particles!=128:
            raise ValueError('128 fresh physical prior particles and a public tape required')
        root=len(tape.slots)
        prior=[event_seed(seed,'physical-prior',i)%(2**31-1) for i in range(128)]
        weights=ParticleWeights(prior)
        values=[]
        # With no arrived ACK/NACK, likelihood contains only passive radio
        # reports. Packet simulation cannot affect those exogenous measurements.
        measured=any(k is not None and bool(v.any()) for k,_,_,v in tape.reports.values())
        for i,particle in enumerate(prior):
            self.posterior_particle_calls += 1
            if tape.feedback:
                world,ll=self._reconstruct(tape,particle,event_seed(seed,'conditional-past',i)%(2**31-1))
                radio=world.radio
                # Re-evaluating the prior historical measurements, before branching.
                radio.report_seed=radio.seed
            else:
                ll=np.zeros(root+1)
                if not measured:
                    values.append(ll)
                    continue
                from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
                radio=TemporalRadio(self.p,int(particle),self.device)
            last=None
            for t,(measurement,actual,rates,valid) in sorted(tape.reports.items()):
                if measurement is None or measurement==last or not bool(valid.any()):
                    continue
                last=measurement
                # Hypothetical likelihood is evaluated without dropping an observed report.
                from dataclasses import replace
                radio.p=replace(self.p,missing=0.)
                radio.report=None
                radio.publish(t)
                obs=actual.precoder_directions[0,valid]
                pred=radio.report.precoder_directions[0,valid]
                ri=actual.recommended_rank[0,valid]
                rj=radio.report.recommended_rank[0,valid]
                overlap=torch.einsum('ubix,ubjx->ubij',obs.conj(),pred).abs().square()
                layers=torch.arange(2,device=ri.device)
                mask=(layers[None,:]<ri[:,None])[:,None,:,None] & (layers[None,:]<rj[:,None])[:,None,None,:]
                chord=(1-(overlap*mask).sum((-1,-2))/torch.minimum(ri,rj)[:,None]).clamp(0,1)
                ll[t]+=report_log_likelihood((rates[valid]*15/8).round().cpu().numpy(),
                      (radio.rates[valid]*15/8).round().cpu().numpy(),actual.recommended_rank[0,valid].cpu().numpy(),
                      radio.report.recommended_rank[0,valid].cpu().numpy(),chord.cpu().numpy())
            values.append(ll)
        increments=np.asarray(values)
        rng=np.random.default_rng(seed)
        for t in range(root+1):
            ancestors=weights.update(increments[:,t],rng,t)
            increments=increments[ancestors]
        self.diagnostics=weights.diagnostics
        return CausalBelief(root,tape.reports[root][0] or 0,torch.tensor(weights.ids.copy())[:,None],
                           torch.tensor(weights.logw), 'causal_prior:independent-uma-public-prefix')

    def proposals(self,public_history,student,*,focal_cell,count,seed):
        plans,dups=root_candidates(public_history.observations[focal_cell],student,seed)
        public_history.duplicates=dups
        self.focal=focal_cell
        self.root_seed=seed
        return tuple(Candidate(actions,origin,i) for i,(actions,origin) in enumerate(plans))

    @torch.no_grad()
    def evaluate(self,public_history,belief,candidate,*,student,frozen_value,duals,horizon,scenario_seed):
        if horizon!=16 or not torch.equal(duals.cpu(),self.prices.cpu()):
            raise ValueError('Unexpected P planning horizon or prices')
        self.scenario_evaluation_calls += 1
        rng=np.random.default_rng(scenario_seed)
        index=rng.choice(128,p=torch.softmax(belief.log_weights,0).numpy())
        particle=int(belief.particle_states[index,0])
        world,_=self._reconstruct(public_history,particle,scenario_seed%(2**31-1))
        return self.rollout(world,public_history,candidate,student,frozen_value,duals,horizon,scenario_seed)

    @torch.no_grad()
    def evaluate_candidates(self,tape,belief,plans,*,student,frozen_value,duals,horizon,seeds):
        from time import perf_counter
        from oran_scheduler.simulator.temporal_snapshot import boundary,rewind
        from oran_scheduler.utils.physical_rng import capture_rng,restore_rng
        if horizon!=16 or not torch.equal(duals.cpu(),self.prices.cpu()):
            raise ValueError('Unexpected teacher horizon or prices')
        scores=torch.empty(len(plans),len(seeds),dtype=torch.float64)
        for column,seed in enumerate(seeds):
            start=perf_counter()
            index=np.random.default_rng(seed).choice(128,p=belief.log_weights.softmax(0).numpy())
            world,_=self._reconstruct(tape,int(belief.particle_states[index,0]),seed%(2**31-1),confirmed_shortcut=True)
            if not world.hypothetical: raise ValueError('Planner requires an independent world')
            root=boundary(world) if len(plans)>1 else None
            rng=capture_rng()
            self.prefix_seconds+=perf_counter()-start
            try:
                for i,plan in enumerate(plans):
                    if i:
                        rewind(world,root)
                        restore_rng(rng)
                        self.branch_restores+=1
                    start=perf_counter()
                    scores[i,column]=self.rollout(world,tape,plan,student,frozen_value,duals,horizon,seed)
                    self.rollout_seconds+=perf_counter()-start
                    self.scenario_evaluation_calls+=1
            finally:
                restore_rng(rng)
        return scores

    @torch.no_grad()
    def rollout(self,world,public_history,candidate,student,frozen_value,duals,horizon,scenario_seed):
        total=0.
        root=len(public_history.slots)
        # Each cell and physical decision re-seeds its own policy sampling,
        # independent of candidate multiplicity and scenario loop order.
        for depth in range(min(horizon,self.p.total-root)):
            forced={self.focal:candidate.actions} if depth==0 else None
            # Other root cells share one frozen draw across all candidates
            # AND all scenarios. Focal-cell teacher forcing consumes no RNG.
            if depth==0:
                for c,o in public_history.observations.items():
                    if c!=self.focal:
                        gen=torch.Generator(device=self.device).manual_seed(event_seed(self.root_seed,'other-root',c))
                        forced[c]=student(o,generator=gen).actions
            tr,_,_=world.policy_step('P',student,greedy=False,record=False,forced_actions=forced,
                policy_seed=scenario_seed)
            self.scenario_ttis+=1
            fb=torch.tensor([tr.cells[c].reward_and_costs for c in range(21)],dtype=torch.float64)
            total+=float((fb[:,0]-(fb[:,1:]*duals.cpu()).sum(-1)).mean())
            if tr.terminated:
                return total
        vals=frozen_value(capture_public_frame(world.net.states).to(self.device)).cpu().double()
        return total+float((vals[:,0]-(vals[:,1:]*duals.cpu()).sum(-1)).mean())

    @torch.no_grad()
    def forecast(self,tape,belief,decisions,txs,seed,draws=16):
        """Prequential prediction of NEXT public reports and ACKs under fixed submitted plans."""
        rng=np.random.default_rng(seed)
        reports=[]
        acks=[]
        for i in range(draws):
            index=rng.choice(128,p=torch.softmax(belief.log_weights,0).numpy())
            scenario=int(rng.integers(1,2**31-1))
            world,_=self._reconstruct(tape,int(belief.particle_states[index,0]),scenario,confirmed_shortcut=True)
            t=len(tape.slots)
            tr=world.net.step(decisions=decisions,transmissions=txs,current_h_freq=world.radio.frame(t),
                      next_arrivals=world.arrivals(t+1))
            if tr.terminated:raise ValueError('Terminal forecast has no next radio report')
            reports.append((world.radio.rates.detach().cpu()*15/8,world.radio.valid.cpu()))
            acks.append({(c,e.ue,e.sent_tti):e.ack for c,row in tr.cells.items()
                         for e in row.next_state.packets.arrived_feedback})
        return reports,acks
