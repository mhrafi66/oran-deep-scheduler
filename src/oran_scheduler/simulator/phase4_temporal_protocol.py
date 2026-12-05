"""Clock, identities and matched traffic for bounded and full temporal worlds.

Traffic profiles (``TemporalProtocol.traffic``):

* ``'legacy'``: every UE sends ``packet_bytes`` packets with probability
  ``arrival_probability`` per TTI (all UEs at t = 0), deadlines
  ``deadline // (1, 2, 4)[u % 3]``. The Campaign21 setting.
* ``'nokia_train'``: the Nokia anchor paper's training traffic in the same
  6.6 MHz band: half the UEs full buffer, half FTP model 3 with 1.5 kB packets
  at 500 packets/s.
* ``'qos_mix'``: delay-critical and throughput traffic together (research
  objective 1): UEs rotate over four flow types (``u % 4``), see
  :data:`FLOW_TYPES`.

Every flow needs a finite deadline (the Phase IV packet world drops expired
packets), so best-effort flows use a 512-TTI (256 ms) budget, close to 5QI 9's
300 ms. Full buffer is a 20 kB chunk every TTI with the queue capped at 64 kB:
the UE always has data and the packet list stays short.
"""
from dataclasses import dataclass
from math import isfinite
from .service_aware_traffic import FlowPacketArrival
from oran_scheduler.utils.event_rng import event_uniform


@dataclass(frozen=True)
class FlowType:
    """One kind of traffic: what a UE of this type offers and how long a packet may wait."""
    name: str
    traffic_class: int          # 0, 1, 2: index used for per-class statistics and dual prices
    five_qi: int
    packet_bytes: int
    arrival_probability: float  # per 0.5 ms TTI (Bernoulli approximation of a Poisson rate)
    pdb_ttis: int               # packet delay budget including the arrival slot
    max_queue_bytes: int | None = None


BEST_EFFORT_PDB_TTIS = 512
FLOW_TYPES = {
    # 256 B every 2 ms on average (1 Mbps), 5 ms budget: control / industrial / cloud-gaming input.
    'delay_critical': FlowType('delay_critical', 0, 82, 256, 0.25, 10),
    # 1.5 kB at 200 packets/s (2.4 Mbps), 20 ms budget: interactive video / XR-like.
    'interactive': FlowType('interactive', 1, 80, 1500, 0.10, 40),
    # Nokia training FTP3: 1.5 kB at 500 packets/s (6 Mbps offered).
    'ftp3': FlowType('ftp3', 2, 9, 1500, 0.25, BEST_EFFORT_PDB_TTIS, 256_000),
    # Always backlogged.
    'full_buffer': FlowType('full_buffer', 2, 9, 20_000, 1.0, BEST_EFFORT_PDB_TTIS, 64_000),
}
TRAFFIC_PROFILES = {
    'nokia_train': ('full_buffer', 'ftp3'),
    'qos_mix': ('delay_critical', 'interactive', 'ftp3', 'full_buffer'),
}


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
    traffic: str = 'legacy'
    # HARQ processes per UE (1 = stop and wait, the Campaign21 setting; NR default 8).
    harq_processes: int = 1

    def __post_init__(self):
        for name, low, high in (('active_cells',1,21),('users',1,40),('injection',1,4096),
                                ('deadline',1,512),('ack_delay',1,16),('report_age',0,32),
                                ('report_period',1,32),('packet_bytes',1,1000000),('harq_processes',1,16)):
            v = getattr(self,name)
            if type(v) is not int or not low <= v <= high:
                raise ValueError(f'Invalid {name}')
        if self.prbs not in (18,273) or not 0 <= self.missing <= 1 or not 0 <= self.arrival_probability <= 1:
            raise ValueError('Invalid BWP or probability')
        if not isfinite(self.nmse_db) or not -100 <= self.nmse_db <= 0 or not 0 <= self.speed_kmh <= 150:
            raise ValueError('Invalid measurement error or UE velocity')
        if self.traffic != 'legacy':
            if self.traffic not in TRAFFIC_PROFILES:
                raise ValueError(f'Unknown traffic profile {self.traffic!r}')
            longest = max(self.deadline_for(u) for u in range(self.users))
            if self.deadline < longest:
                raise ValueError(f'deadline must cover the longest packet budget ({longest} TTIs)')

    def flow_type(self, user):
        """The FlowType of local UE ``user`` (None for legacy traffic)."""
        if self.traffic == 'legacy':
            return None
        kinds = TRAFFIC_PROFILES[self.traffic]
        return FLOW_TYPES[kinds[user % len(kinds)]]

    def class_for(self, user):
        kind = self.flow_type(user)
        return user % 3 if kind is None else kind.traffic_class

    def five_qi_for(self, user):
        kind = self.flow_type(user)
        return (1, 2, 3)[user % 3] if kind is None else kind.five_qi

    def max_queue_for(self, user):
        kind = self.flow_type(user)
        return None if kind is None else kind.max_queue_bytes

    @property
    def total(self):
        return self.injection + self.deadline + self.ack_delay

    def report_time(self, decision):
        measured = decision - self.report_age
        return None if measured < 0 else measured - measured % self.report_period

    def deadline_for(self, user):
        kind = self.flow_type(user)
        if kind is not None:
            return kind.pdb_ttis
        return max(1, self.deadline // (1,2,4)[user % 3])

    def arrivals(self, seed, t):
        if not 0 <= t < self.injection:
            return {}
        if self.traffic != 'legacy':
            offers = {}
            for c in range(self.active_cells):
                cell = []
                for u in range(self.users):
                    kind = self.flow_type(u)
                    if kind.arrival_probability >= 1 or event_uniform(seed, 'traffic', c, u, t) < kind.arrival_probability:
                        cell.append(FlowPacketArrival(u, 'service', kind.packet_bytes))
                offers[c] = tuple(cell)
            return offers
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
