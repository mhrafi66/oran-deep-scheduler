"""Link-level realism switches for the Phase IV temporal world.

The 2026-12-03 simulator audit found that the temporal world picked MCS from a SINR estimate that was far too
optimistic:

* the CSI report and the MCS-selection SINR ignored inter-cell interference,
* the receiver had no noise figure,
* the full 44 dBm gNB power was squeezed into the 18-PRB reduced band, and
* there was no outer-loop link adaptation (OLLA) to correct the bias.

Each fix is an independent switch in :class:`RadioFidelity`. The default
instance reproduces the legacy behaviour bit for bit, so earlier runs and
checkpoints stay reproducible. :meth:`RadioFidelity.realistic` turns every
fix on.

References
----------
* 3GPP TS 38.214, Table 5.2.2.1-3 (4-bit CQI table 2, up to 256QAM).
* 3GPP TR 38.901 / TR 38.802 evaluation assumptions (UE noise figure 9 dB,
  gNB power spread over the full carrier).
* OLLA as in Sionna 2.0.1 ``sionna.sys.OuterLoopLinkAdaptation`` and the
  classic jump algorithm (Pedersen et al., VTC 2007): every NACK lowers the
  usable SINR by ``step_db``, every ACK raises it by
  ``step_db * target / (1 - target)``, so the long-run BLER settles at the
  target.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import torch

BOLTZMANN = 1.380649e-23

# TS 38.214 Table 5.2.2.1-3: spectral efficiency (bits/RE per layer) for
# CQI 0..15. CQI 0 means "out of range".
CQI_TABLE2_EFFICIENCY = (
    0.0, 0.1523, 0.3770, 0.8770, 1.4766, 1.9141, 2.4063, 2.7305,
    3.3223, 3.9023, 4.5234, 5.1152, 5.5547, 6.2266, 6.9141, 7.4063,
)


@dataclass(frozen=True)
class RadioFidelity:
    """Which link-level fixes are active.

    Attributes
    ----------
    interference_aware_csi:
        The UE measures inter-cell interference at the CSI occasion (as with
        a CSI-IM resource) and both the reported CQI and the gNB's predicted
        SINR use ``signal / (noise + interference)`` instead of
        ``signal / noise``.
    interference_measurement:
        How the UE measures interference at its CSI occasion (only used with
        ``interference_aware_csi``). ``'scheduled'`` = what the neighbour
        cells actually transmitted in that TTI (their real beams and power),
        as a CSI-IM resource would see it. ``'isotropic'`` = a fully loaded
        neighbour spreading power evenly over its ports (a coarse proxy).
    interference_filter:
        Weight of the newest interference measurement in a per-UE running
        average (1.0 = use the latest occasion only).
    cqi_3gpp_table:
        Quantise the reported per-layer spectral efficiency down to the
        3GPP CQI table 2 instead of a uniform 4-bit grid clipped at 8 bits/RE.
    olla:
        Per-UE outer-loop correction of the MCS-selection SINR driven by
        first-transmission HARQ ACK/NACK.
    olla_fast_start_step_db:
        Step per NACK while a UE has not had its first ACK (0 = off, plain
        OLLA). A cold-started UE whose CQI is several dB optimistic then
        reaches a working MCS in a few transmissions instead of ~10; after
        the first ACK the normal ``olla_step_db`` rule takes over.
    olla_cell_prior:
        A UE with no feedback yet starts from the mean offset of the UEs of
        its cell that have feedback (a cell-level initial offset), instead
        of from 0 dB.
    full_carrier_psd:
        Spread the 44 dBm gNB power over the full 273-PRB carrier, so the
        18-PRB reduced band sees the per-RE power of a real 100 MHz cell.
    noise_figure_db:
        UE receiver noise figure added to thermal noise.
    strongest_cell_association:
        Drop a larger pool of UEs and give every cell UEs whose strongest
        received cell (wideband gain incl. path loss, shadowing and antenna
        pattern) is that cell, as in 3GPP RSRP-based association. Without it
        a UE stays with the sector it was dropped in, and about half the UEs
        then have a stronger interferer than server.
    association_pool_factor:
        Pool size per sector as a multiple of the UEs kept per cell.
    background_load:
        When only some of the 21 sectors are simulated (a small run), the
        others transmit at full load as isotropic background interferers, both
        at decode and in the UE's CSI-IM measurement. No effect with all 21
        cells active. Lets a 3- or 4-cell run see a realistic interference
        level, so small GPUs can run small worlds and big GPUs the full one.
    data_re_per_prb:
        PDSCH data resource elements per PRB used for transport block size.
        156 = 13 symbols x 12 with no DMRS; 144 leaves room for one control
        symbol; 132 adds two DMRS symbols.
    csi_reuse_last_report:
        When a UE's CSI report is lost (``protocol.missing``), the gNB keeps
        using that UE's last delivered report, as a real gNB does, instead of
        treating the UE as unknown (a 0.1 bits/RE placeholder rate, a blind
        DFT beam and MCS 2). The placeholder remains only for a UE that has
        never delivered a report.
    rank_adaptation:
        ``'shannon'`` (legacy): the reported rank is whichever of rank 1 / 2
        has the larger summed Shannon capacity, which picks rank 2 almost
        always, even at the cell edge. ``'cqi_olla'``: the UE picks the rank
        whose CQI-table rate is larger (a weak second layer quantises to CQI 0
        and adds nothing), and the gNB lowers rank 2 to rank 1 when the
        SINR after the UE's OLLA back-off makes rank 1 the better choice
        (outer-loop rank adaptation; the gNB never raises the UE's rank).
        ``'rank1'``: every UE single-layer (diagnostic reference, to measure
        what rank 2 is worth under imperfect CSI).
    indoor_speed_kmh:
        Speed of indoor UEs (the topology marks ~80% of UEs indoor, as 3GPP
        UMa / dense urban). Outdoor UEs keep the protocol speed. Negative =
        every UE moves at the protocol speed (legacy). 3GPP TR 38.913 dense
        urban: indoor 3 km/h, outdoor (in car) 30 km/h.
    olla_scheduler_rates:
        The scheduler's per-(UE, RBG) rate estimate (PF metric and the
        buffer-aware "how many RBGs does this queue need" estimate) uses the
        CQI rate after the UE's OLLA back-off, at the rank that will really be
        transmitted, instead of the raw reported CQI. The raw CQI is several
        dB optimistic until OLLA corrects it, so without this PF gives a UE
        too few RBGs for its queue and the rest of the packet waits.
    harq_chase_combining:
        A HARQ retransmission is decoded with the sum of the actual SINRs of
        all its attempts (Chase combining; same RBGs, rank and MCS), instead
        of as an independent new attempt.
    mobility_update_m:
        UEs move at their drop velocity (``phase4_mobility``). A UE's channel
        model is moved to its current position each time it has travelled
        this many metres since the last update (0 = UEs stay where they were
        dropped; velocity then only causes Doppler). 0.5 m refreshes a
        30 km/h UE every 60 ms and a 3 km/h UE every 600 ms.
    handover:
        A3 handover between the simulated cells (``phase4_handover``). Each UE
        measures the RSRP of every cell at its CSI occasions and filters it
        (3GPP layer-3 filter, ``handover_l3_k``). When a neighbour is
        ``handover_hysteresis_db`` stronger than the serving cell for
        ``handover_ttt_ms`` (time to trigger), the UE is handed over: its
        unfinished packets are forwarded to the target cell with their
        original deadlines, it gets no service for ``handover_interruption_ms``
        (RACH + RRC reconfiguration), and it must send a new CSI report to the
        target before it gets a measured rate. Needs ``interference_aware_csi``
        (the RSRP comes from the same all-cell CSI-RS measurement).
    """

    interference_aware_csi: bool = False
    cqi_3gpp_table: bool = False
    interference_measurement: str = 'isotropic'
    interference_filter: float = 1.0
    olla: bool = False
    olla_step_db: float = 1.0
    olla_bler_target: float = 0.10
    olla_offset_limit_db: float = 20.0
    olla_fast_start_step_db: float = 0.0
    olla_cell_prior: bool = False
    full_carrier_psd: bool = False
    strongest_cell_association: bool = False
    association_pool_factor: int = 3
    background_load: bool = False
    noise_figure_db: float = 0.0
    data_re_per_prb: int = 156
    gnb_power_dbm: float = 44.0
    carrier_prbs: int = 273
    noise_temperature_k: float = 294.0
    csi_reuse_last_report: bool = False
    rank_adaptation: str = 'shannon'
    indoor_speed_kmh: float = -1.0
    olla_scheduler_rates: bool = False
    harq_chase_combining: bool = False
    mobility_update_m: float = 0.0
    handover: bool = False
    handover_hysteresis_db: float = 3.0
    handover_ttt_ms: float = 160.0
    handover_interruption_ms: float = 30.0
    handover_l3_k: int = 4

    def __post_init__(self):
        for name in ('olla_step_db', 'olla_offset_limit_db', 'gnb_power_dbm', 'noise_temperature_k'):
            if not isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite')
        if not 0 < self.olla_bler_target < 1 or self.olla_step_db <= 0:
            raise ValueError('OLLA needs a BLER target in (0, 1) and a positive step')
        if not 0 <= self.olla_fast_start_step_db <= 10:
            raise ValueError('olla_fast_start_step_db must lie in [0, 10]')
        if self.interference_measurement not in ('isotropic', 'scheduled'):
            raise ValueError("interference_measurement must be 'isotropic' or 'scheduled'")
        if not 0 < self.interference_filter <= 1:
            raise ValueError('interference_filter must lie in (0, 1]')
        if not 0 <= self.noise_figure_db <= 20:
            raise ValueError('Noise figure must lie in [0, 20] dB')
        if self.data_re_per_prb not in (132, 144, 156):
            raise ValueError('data_re_per_prb must be 132, 144 or 156')
        if type(self.association_pool_factor) is not int or not 2 <= self.association_pool_factor <= 8:
            raise ValueError('association_pool_factor must be an integer in [2, 8]')
        if type(self.carrier_prbs) is not int or self.carrier_prbs < 1:
            raise ValueError('carrier_prbs must be a positive integer')
        if self.rank_adaptation not in ('shannon', 'cqi_olla', 'rank1'):
            raise ValueError("rank_adaptation must be 'shannon', 'cqi_olla' or 'rank1'")
        if not isfinite(self.mobility_update_m) or self.mobility_update_m < 0:
            raise ValueError('mobility_update_m must be a finite nonnegative distance')
        if not isfinite(self.indoor_speed_kmh) or self.indoor_speed_kmh > 150:
            raise ValueError('indoor_speed_kmh must be finite and at most 150 (negative = off)')
        if not (isfinite(self.handover_hysteresis_db) and 0 <= self.handover_hysteresis_db <= 20
                and isfinite(self.handover_ttt_ms) and 0 <= self.handover_ttt_ms <= 5120
                and isfinite(self.handover_interruption_ms) and 0.5 <= self.handover_interruption_ms <= 1000):
            raise ValueError('Handover hysteresis 0-20 dB, TTT 0-5120 ms, interruption 0.5-1000 ms')
        if type(self.handover_l3_k) is not int or not 0 <= self.handover_l3_k <= 19:
            raise ValueError('handover_l3_k must be an integer in [0, 19] (TS 38.331 filterCoefficient)')
        if self.handover and not self.interference_aware_csi:
            raise ValueError('handover needs interference_aware_csi (all-cell CSI-RS measurement)')

    @classmethod
    def legacy(cls) -> 'RadioFidelity':
        """Behaviour of every run before the 2026-12 audit."""
        return cls()

    @classmethod
    def step1(cls) -> 'RadioFidelity':
        """Audit step 1 (link adaptation), as validated on 2026-12-04 morning.

        7 drops (21 cells x 20 UEs, 300 TTIs, buffer-aware PF, all UEs 30 km/h,
        CSI every 1 ms): first-transmission BLER over the last 50 TTIs
        0.099-0.129 (mean 0.110), on-time bytes 73-77%. The interference average
        (weight 0.2), the OLLA fast start and the cell prior bring a cold-started
        network to the 10% target within ~60 TTIs. This is what ``realistic()``
        meant before step 1b.
        """
        return cls(interference_aware_csi=True, interference_measurement='scheduled', interference_filter=0.2,
                   cqi_3gpp_table=True, olla=True, olla_fast_start_step_db=3.0, olla_cell_prior=True,
                   full_carrier_psd=True, noise_figure_db=9.0, data_re_per_prb=144,
                   strongest_cell_association=True, background_load=True)

    @classmethod
    def realistic(cls) -> 'RadioFidelity':
        """Step 1 plus step 1b: the current realistic setting.

        Adds last-report reuse for lost CSI, CQI-table rank selection with OLLA
        rank fall-back, indoor UEs at 3 km/h, and OLLA-corrected scheduler rate
        estimates. Use it with a CSI report period of 10 TTIs (5 ms) and age 4
        (2 ms) in the protocol. Measured 2026-12-04 evening (300 TTIs, PF): with
        report reuse no grant lacks CSI (was 22%) on 7 drops; adding the
        OLLA-corrected rates lifts on-time bytes from 79% to 92% (1 ms class
        55% -> 87%) on 2 drops. See docs/SIMULATOR_STEP1B_CSI_RANK_MOBILITY.md.
        """
        return replace(cls.step1(), csi_reuse_last_report=True, rank_adaptation='cqi_olla',
                       indoor_speed_kmh=3.0, olla_scheduler_rates=True)

    @classmethod
    def system_level(cls) -> 'RadioFidelity':
        """Step 2: ``realistic()`` plus HARQ soft combining, UE mobility and handover.

        Use it with ``TemporalProtocol(harq_processes=8, report_period=10,
        report_age=4)``. Validated 2026-12-05 (21 cells x 20 UEs, buffer-aware PF):
        - 8 HARQ processes with Chase combining vs stop-and-wait, 4 drops: BLER over
          all transmissions 0.13 -> 0.095, cell throughput +3%;
        - handover vs mobility alone, 6 paired drops of 1.5 s: no network-level
          change (every KPI difference within its standard error), no ping-pong,
          and UEs that would stay attached to a cell they moved away from are
          rescued (mean +0.23 Mbps for the 42 handed-over UEs).
        See docs/SIMULATOR_STEP2_SYSTEM_LEVEL.md.
        """
        return replace(cls.realistic(), harq_chase_combining=True, mobility_update_m=0.5, handover=True)

    @property
    def is_legacy(self) -> bool:
        return self == RadioFidelity()

    def power_per_subcarrier_w(self, band_subcarriers: int) -> float:
        total = 10 ** ((self.gnb_power_dbm - 30.) / 10)
        spread = 12 * self.carrier_prbs if self.full_carrier_psd else band_subcarriers
        return total / spread

    def noise_per_subcarrier_w(self, subcarrier_spacing_hz: float) -> float:
        thermal = BOLTZMANN * self.noise_temperature_k * subcarrier_spacing_hz
        if self.noise_figure_db == 0:
            return thermal  # keeps the legacy float exactly
        return thermal * 10 ** (self.noise_figure_db / 10)


def parse_fidelity(text: str) -> RadioFidelity:
    """RadioFidelity from a command-line spec, as the run scripts' ``FIDELITY`` variable gives it.

    ``''`` or ``legacy``: the legacy behaviour. ``realistic`` / ``system_level``: that preset. Then an
    optional comma list of field overrides, e.g. ``system_level,handover=0`` or
    ``full_carrier_psd,noise_figure_db=9`` (a bare name turns a flag on).
    """
    if text in ('', 'legacy'):
        return RadioFidelity.legacy()
    items = text.split(',')
    base = RadioFidelity()
    if items[0] in ('realistic', 'system_level'):
        base, items = getattr(RadioFidelity, items[0])(), items[1:]
    fields = dict(base.__dict__)
    for item in items:
        name, _, value = item.partition('=')
        default = getattr(RadioFidelity(), name)
        if isinstance(default, bool):
            fields[name] = value.lower() not in ('0', 'false', 'off')
        else:
            fields[name] = value if isinstance(default, str) else type(default)(value)
    return RadioFidelity(**fields)


def quantize_to_cqi_table(rate_bits_per_re: torch.Tensor, layers: torch.Tensor | int) -> torch.Tensor:
    """Round a reported rate down to the nearest 3GPP CQI-table-2 efficiency.

    ``rate_bits_per_re`` is the total over ``layers`` spatial layers. 3GPP
    reports one CQI per codeword, so the per-layer efficiency is quantised
    and multiplied back by the layer count.
    """
    table = rate_bits_per_re.new_tensor(CQI_TABLE2_EFFICIENCY)
    layers = torch.as_tensor(layers, dtype=rate_bits_per_re.dtype, device=rate_bits_per_re.device)
    per_layer = rate_bits_per_re / layers
    index = torch.searchsorted(table, per_layer.contiguous(), right=True) - 1
    return table[index.clamp(0, len(table) - 1)] * layers


def cqi_rank_selection(mode_sinr: torch.Tensor, rbg_weights: torch.Tensor,
                       backoff_db: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank (1 or 2) and per-RBG CQI rate of each UE from its two SVD mode SINRs.

    ``mode_sinr`` is [..., UE, RBG, 2]: the SINR of each eigen-mode if it got
    the full power. Rank 1 puts all power on mode 0; rank 2 splits it evenly.
    Each option is scored by its CQI-table-2 rate (one CQI per codeword,
    :func:`quantize_to_cqi_table`), weighted by RBG width, and the larger one
    wins. Unlike the Shannon comparison, a second layer that quantises to a
    low CQI no longer looks free.

    ``backoff_db`` ([..., UE], optional) lowers every SINR first. The gNB uses
    it with the OLLA offsets, so a UE whose CQI has proven optimistic falls
    back to rank 1 when that is the better choice after the correction.

    Returns ``rank`` [..., UE] (long) and ``rate`` [..., UE, RBG] in bits/RE at
    that rank.
    """
    if backoff_db is not None:
        mode_sinr = mode_sinr * (10 ** (-backoff_db / 10))[..., None, None]
    one = quantize_to_cqi_table(torch.log2(1 + mode_sinr[..., 0]), 1)
    two = quantize_to_cqi_table(torch.log2(1 + mode_sinr / 2).sum(-1), 2)
    rank_two = (two * rbg_weights).sum(-1) > (one * rbg_weights).sum(-1)
    rate = torch.where(rank_two[..., None], two, one)
    return torch.where(rank_two, 2, 1).to(torch.long), rate


class OuterLoopLA:
    """Per-UE OLLA offsets, updated only from feedback the gNB has received.

    The offset is in dB and is *subtracted* from the predicted SINR before
    inner-loop MCS selection (same sign convention as Sionna). Only first
    transmissions count: HARQ retransmissions reuse the original MCS, so
    their outcome says nothing about the current link estimate.
    """

    def __init__(self, fidelity: RadioFidelity):
        self.step_nack = float(fidelity.olla_step_db)
        target = float(fidelity.olla_bler_target)
        self.step_ack = self.step_nack * target / (1 - target)
        self.limit = float(fidelity.olla_offset_limit_db)
        self.fast_step = float(fidelity.olla_fast_start_step_db)
        self.cell_prior = bool(fidelity.olla_cell_prior)
        self.offset_db: dict[tuple[int, int], float] = {}
        self.had_ack: set[tuple[int, int]] = set()
        self.acks = self.nacks = 0

    def _prior(self, cell: int) -> float:
        if not self.cell_prior:
            return 0.0
        known = [v for (c, _), v in self.offset_db.items() if c == cell]
        return sum(known) / len(known) if known else 0.0

    def offset(self, cell: int, ue: int) -> float:
        value = self.offset_db.get((cell, ue))
        return self._prior(cell) if value is None else value

    def offsets(self, cells: int, users: int) -> list[float]:
        """Offsets of every (cell, local UE), cell-major, with each cell prior computed once."""
        prior = [self._prior(c) for c in range(cells)]
        return [self.offset_db.get((c, u), prior[c]) for c in range(cells) for u in range(users)]

    def offsets_at(self, slots) -> list[float]:
        """Offsets of an explicit list of (cell, local UE) pairs; ``None`` (no cell) gives 0."""
        prior = {}
        out = []
        for slot in slots:
            if slot is None:
                out.append(0.0)
                continue
            c, u = slot
            if c not in prior:
                prior[c] = self._prior(c)
            out.append(self.offset_db.get((c, u), prior[c]))
        return out

    def forget(self, cell: int, ue: int) -> None:
        """Drop a UE's offset when it leaves the cell (handover); a new UE in the slot starts from the prior."""
        self.offset_db.pop((cell, ue), None)
        self.had_ack.discard((cell, ue))

    def update(self, feedback) -> None:
        """Consume an iterable of ``ArrivedFeedback`` messages."""
        for msg in feedback:
            if msg.attempt != 1:
                continue
            key = (msg.cell, msg.ue)
            value = self.offset(msg.cell, msg.ue)
            if msg.ack:
                value -= self.step_ack
                self.acks += 1
                self.had_ack.add(key)
            else:
                fast = self.fast_step > 0 and key not in self.had_ack
                value += self.fast_step if fast else self.step_nack
                self.nacks += 1
            self.offset_db[key] = min(self.limit, max(-self.limit, value))


def db_to_linear_scale(offset_db: float) -> float:
    """Linear SINR multiplier that applies a ``-offset_db`` correction."""
    return 10 ** (-offset_db / 10)


__all__ = ['RadioFidelity', 'OuterLoopLA', 'quantize_to_cqi_table', 'cqi_rank_selection',
           'CQI_TABLE2_EFFICIENCY', 'db_to_linear_scale']
