"""Clock, identities and matched traffic for bounded and full temporal worlds."""
from dataclasses import dataclass
from math import isfinite
from .service_aware_traffic import FlowPacketArrival
from oran_scheduler.utils.event_rng import event_uniform


@dataclass(frozen=True)
class TemporalProtocol:
    active_cells: int = 3
    users: int = 12
    prbs: int = 18
    injection: int = 6
    deadline: int = 8
    ack_delay: int = 2
    report_age: int = 2
    report_period: int = 2
    missing: float = .05
    nmse_db: float = -20.
    speed_kmh: float = 30.
    packet_bytes: int = 128
    arrival_probability: float = .35

    def __post_init__(self):
        for name, low, high in (('active_cells',1,21),('users',1,40),('injection',1,4096),
                                ('deadline',1,512),('ack_delay',1,16),('report_age',0,32),
                                ('report_period',1,32),('packet_bytes',1,1000000)):
            v = getattr(self,name)
            if type(v) is not int or not low <= v <= high:
                raise ValueError(f'Invalid {name}')
        if self.prbs not in (18,273) or not 0 <= self.missing <= 1 or not 0 <= self.arrival_probability <= 1:
            raise ValueError('Invalid BWP or probability')
        if not isfinite(self.nmse_db) or not -100 <= self.nmse_db <= 0 or not 0 <= self.speed_kmh <= 150:
            raise ValueError('Invalid measurement error or UE velocity')

    @property
    def total(self):
        return self.injection + self.deadline + self.ack_delay

    def report_time(self, decision):
        measured = decision - self.report_age
        return None if measured < 0 else measured - measured % self.report_period

    def deadline_for(self, user):
        return max(1, self.deadline // (1,2,4)[user % 3])

    def arrivals(self, seed, t):
        if not 0 <= t < self.injection:
            return {}
        # Initial all-pool offered demand deliberately exercises >10 eligibility.
        # Subsequent independent sparse offers are matched across all policies.
        return {c: tuple(FlowPacketArrival(u, 'service', self.packet_bytes)
                         for u in range(self.users) if t == 0 or
                         event_uniform(seed,'traffic',c,u,t) < self.arrival_probability)
                for c in range(self.active_cells)}


class PosteriorTraffic:
    """Beta-Bernoulli future offers, fitted only to previous public arrivals.

    Use other UEs of the same class as a weak prior for a UE with few offers.
    The forced initialization burst is excluded from Bernoulli exposure.
    """
    def __init__(self,p,slots,particle_seed,scenario_seed):
        import numpy as np
        self.p,self.seed=p,scenario_seed
        observed=slots[:max(0,p.injection-1)]
        counts=np.zeros((p.active_cells,p.users))
        for _,_,arrivals in observed:
            for c,offers in arrivals.items():
                for e in offers:counts[c,e.ue_index]+=1
        rng=np.random.default_rng(particle_seed)
        rates=np.empty_like(counts)
        for u in range(p.users):
            peers=np.arange(p.users)%3==u%3
            for c in range(p.active_cells):
                peer_events=counts[:,peers].sum()-counts[c,u]
                peer_trials=len(observed)*(p.active_cells*int(peers.sum())-1)
                mean=(peer_events+4*p.arrival_probability)/(peer_trials+4)
                alpha=.01+4*mean+counts[c,u]
                beta=.01+4*(1-mean)+len(observed)-counts[c,u]
                rates[c,u]=rng.beta(alpha,beta)
        self.rates=rates

    def __call__(self,t):
        if not 0<t<self.p.injection:return {}
        return {c:tuple(FlowPacketArrival(u,'service',self.p.packet_bytes)
                        for u in range(self.p.users) if event_uniform(self.seed,'traffic',c,u,t)<self.rates[c,u])
                for c in range(self.p.active_cells)}
