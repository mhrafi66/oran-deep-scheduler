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
* ``'deadline_v1'``: the pre-registered deadline evaluation traffic
  (``docs/EVALUATION_SPEC_DEADLINE_TRAFFIC.md``). Local UEs 0-3 are 5QI 82
  delay-critical, 4-7 VoIP, the next ``xr_ues`` are TR 38.838 cloud-gaming
  XR, and the rest alternate FTP3 / full buffer. Changing ``xr_ues`` only
  turns best-effort UEs into XR UEs (nested load points).

Every flow needs a finite deadline (the Phase IV packet world drops expired
packets), so best-effort flows use a 512-TTI (256 ms) budget, close to 5QI 9's
300 ms. Full buffer is a 20 kB chunk every TTI with the queue capped at 64 kB:
the UE always has data and the packet list stays short.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor, isfinite
from statistics import NormalDist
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
    # 'bernoulli' (packet_bytes w.p. arrival_probability per TTI), 'xr' (TR 38.838 video frames)
    # or 'voip' (3GPP VoIP on/off model). The last two ignore arrival_probability.
    arrival: str = 'bernoulli'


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
# --- deadline_v1 flows (docs/EVALUATION_SPEC_DEADLINE_TRAFFIC.md) -------------------------------
# 5QI 82 (TS 23.501): delay-critical GBR, PDB 10 ms of which 1 ms is the core-network share, so the
# RAN deadline is 9 ms = 18 TTIs; 255 B (its default maximum data burst), Poisson with a 2 ms mean gap.
FLOW_TYPES['dc_5qi82'] = FlowType('dc_5qi82', 0, 82, 255, 0.25, 18)
# TR 38.838 v17.0.0 cloud gaming (Table 5.4.1-1, baseline 8 Mbps, 60 fps, PDB 15 ms = 30 TTIs).
FLOW_TYPES['xr_cg'] = FlowType('xr_cg', 1, 89, 0, 0.0, 30, arrival='xr')
# 5QI 1 voice: PDB 100 ms minus the 20 ms core-network share = 80 ms = 160 TTIs.
FLOW_TYPES['voip'] = FlowType('voip', 2, 1, 40, 0.0, 160, arrival='voip')

TRAFFIC_PROFILES = {
    'nokia_train': ('full_buffer', 'ftp3'),
    'qos_mix': ('delay_critical', 'interactive', 'ftp3', 'full_buffer'),
    'deadline_v1': None,        # composition depends on xr_ues, see TemporalProtocol.flow_type
}
DEADLINE_V1_DC_UES = 4
DEADLINE_V1_VOICE_UES = 4

TTI_MS = 0.5
# TR 38.838 clause 5.1.1: frame size truncated Gaussian (STD 10.5%, range 50-150% of the mean) and
# arrival jitter truncated Gaussian (mean 0, STD 2 ms, range +-4 ms) on top of periodic arrivals,
# each UE shifted by its own random offset.
XR_RATE_MBPS = 8.0
XR_FPS = 60.0
XR_PERIOD_MS = 1000.0 / XR_FPS
XR_MEAN_BYTES = XR_RATE_MBPS * 1e6 / XR_FPS / 8
XR_JITTER_STD_MS, XR_JITTER_MAX_MS = 2.0, 4.0
# 3GPP VoIP model (AMR 12.2 kbps): a 40 B packet every 20 ms while talking, a 15 B SID every 160 ms in
# silence; two-state Markov chain updated every 20 ms frame with switch probability 0.01 (50% activity).
VOIP_FRAME_TTIS = 40
VOIP_TALK_BYTES, VOIP_SID_BYTES, VOIP_SID_EVERY = 40, 15, 8
VOIP_SWITCH = 0.01

_STD_NORMAL = NormalDist()


def truncated_gaussian(u, mean, std, low, high):
    """Inverse-CDF draw from N(mean, std) truncated to [low, high], driven by one uniform u."""
    a, b = _STD_NORMAL.cdf((low - mean) / std), _STD_NORMAL.cdf((high - mean) / std)
    p = min(max(a + u * (b - a), 1e-12), 1 - 1e-12)
    return min(max(mean + std * _STD_NORMAL.inv_cdf(p), low), high)


def xr_frame(seed, cell, ue, k):
    """(arrival TTI, bytes) of frame k of an XR UE; arrival may be negative for k = 0."""
    offset = event_uniform(seed, 'xr-offset', cell, ue) * XR_PERIOD_MS
    jitter = truncated_gaussian(event_uniform(seed, 'xr-jitter', cell, ue, k), 0., XR_JITTER_STD_MS,
                                -XR_JITTER_MAX_MS, XR_JITTER_MAX_MS)
    size = truncated_gaussian(event_uniform(seed, 'xr-size', cell, ue, k), XR_MEAN_BYTES,
                              .105 * XR_MEAN_BYTES, .5 * XR_MEAN_BYTES, 1.5 * XR_MEAN_BYTES)
    return floor((offset + k * XR_PERIOD_MS + jitter) / TTI_MS), int(round(size))


def xr_arrivals_at(seed, cell, ue, t):
    """Bytes of the XR frames that reach the gNB in TTI t (at most one: period 16.7 ms > jitter spread)."""
    offset = event_uniform(seed, 'xr-offset', cell, ue) * XR_PERIOD_MS
    lo = ceil((t * TTI_MS - XR_JITTER_MAX_MS - TTI_MS - offset) / XR_PERIOD_MS)
    hi = floor((t * TTI_MS + XR_JITTER_MAX_MS + TTI_MS - offset) / XR_PERIOD_MS)
    out = []
    for k in range(max(0, lo), hi + 1):
        tti, size = xr_frame(seed, cell, ue, k)
        if tti == t:
            out.append(size)
    return out


@lru_cache(maxsize=65536)
def voip_talking(seed, cell, ue, frame):
    """Talk (True) or silence state of a VoIP UE in 20 ms frame ``frame``."""
    if frame == 0:
        return event_uniform(seed, 'voip-state', cell, ue, 0) < .5
    prev = voip_talking(seed, cell, ue, frame - 1)
    return prev != (event_uniform(seed, 'voip-state', cell, ue, frame) < VOIP_SWITCH)


def voip_arrival_at(seed, cell, ue, t):
    """Bytes of the VoIP packet in TTI t, or 0."""
    offset = int(event_uniform(seed, 'voip-offset', cell, ue) * VOIP_FRAME_TTIS)
    if t < offset or (t - offset) % VOIP_FRAME_TTIS:
        return 0
    frame = (t - offset) // VOIP_FRAME_TTIS
    if voip_talking(seed, cell, ue, frame):
        return VOIP_TALK_BYTES
    return VOIP_SID_BYTES if frame % VOIP_SID_EVERY == 0 else 0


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
    # deadline_v1 only: XR (cloud gaming) UEs per cell, the swept load.
    xr_ues: int = 0
    # RLC-style segmentation (Phase4PacketWorld): several segments of one packet may be in flight on
    # different HARQ processes. Off = the legacy rule (one TB in flight per packet), kept for replay.
    rlc_segmentation: bool = False

    def __post_init__(self):
        for name, low, high in (('active_cells',1,21),('users',1,40),('injection',1,4096),
                                ('deadline',1,512),('ack_delay',1,16),('report_age',0,32),
                                ('report_period',1,32),('packet_bytes',1,1000000),('harq_processes',1,16)):
            v = getattr(self,name)
            if type(v) is not int or not low <= v <= high:
                raise ValueError(f'Invalid {name}')
        if type(self.rlc_segmentation) is not bool:
            raise ValueError('Invalid rlc_segmentation')
        if self.prbs not in (18,273) or not 0 <= self.missing <= 1 or not 0 <= self.arrival_probability <= 1:
            raise ValueError('Invalid BWP or probability')
        if not isfinite(self.nmse_db) or not -100 <= self.nmse_db <= 0 or not 0 <= self.speed_kmh <= 150:
            raise ValueError('Invalid measurement error or UE velocity')
        if self.traffic != 'legacy':
            if self.traffic not in TRAFFIC_PROFILES:
                raise ValueError(f'Unknown traffic profile {self.traffic!r}')
            fixed = DEADLINE_V1_DC_UES + DEADLINE_V1_VOICE_UES
            if self.traffic == 'deadline_v1' and not (type(self.xr_ues) is int and 0 <= self.xr_ues <= self.users - fixed):
                raise ValueError(f'deadline_v1 needs 0 <= xr_ues <= users - {fixed}')
            longest = max(self.deadline_for(u) for u in range(self.users))
            if self.deadline < longest:
                raise ValueError(f'deadline must cover the longest packet budget ({longest} TTIs)')

    def flow_type(self, user):
        """The FlowType of local UE ``user`` (None for legacy traffic)."""
        if self.traffic == 'legacy':
            return None
        if self.traffic == 'deadline_v1':
            u = user % self.users
            dc, voice = DEADLINE_V1_DC_UES, DEADLINE_V1_DC_UES + DEADLINE_V1_VOICE_UES
            if u < dc:
                return FLOW_TYPES['dc_5qi82']
            if u < voice:
                return FLOW_TYPES['voip']
            if u < voice + self.xr_ues:
                return FLOW_TYPES['xr_cg']
            # Best effort keeps its parity by index, so a larger xr_ues only removes best-effort UEs.
            return FLOW_TYPES['ftp3' if (u - voice) % 2 == 0 else 'full_buffer']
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
                    if kind.arrival == 'xr':
                        cell.extend(FlowPacketArrival(u, 'service', b) for b in xr_arrivals_at(seed, c, u, t))
                    elif kind.arrival == 'voip':
                        b = voip_arrival_at(seed, c, u, t)
                        if b:
                            cell.append(FlowPacketArrival(u, 'service', b))
                    elif kind.arrival_probability >= 1 or event_uniform(seed, 'traffic', c, u, t) < kind.arrival_probability:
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
