"""Causal, fixed-shape Phase IV observation compiler (40 UEs / 18 RBGs).

Only PublicCellObservation, already published report-derived data and prior
public history may enter. No private decode flags, current true H, full packet
records or unreported channel labels are accepted. Unknown radio features have
zero *with invalid masks*, never appear as fictitious valid CSI. A radio-ready
actor must reject an observation whose radio_complete field is False.

The feature order follows Phase IV section 12. The clock/traffic slices are
complete; the report-producer supplies the explicitly validated radio slices.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch

from oran_scheduler.simulator.phase4_packet_world import (
    PublicCellObservation, harq_new_data_blocked, ue_harq,
)
from oran_scheduler.simulator.phase4_objective import Phase4ObjectiveLedger


def _lb(x: float) -> float:
    if x < 0 or not math.isfinite(x):
        raise ValueError('Invalid byte feature')
    return min(1.0, math.log1p(x) / math.log1p(2**20))


def _ln(x: int) -> float:
    if x < 0:
        raise ValueError('Invalid count feature')
    return min(1.0, math.log1p(x) / math.log(257))


def _clamp(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(high, max(low, float(x)))


@dataclass(frozen=True)
class PublishedRadioTensors:
    """Finite causal report-derived numeric features, on CPU, not hidden H.

    `ue_radio` has four normalized columns: solo-SE/8, CQI/15, RI/2, age/32.
    `edge`, `pair`, `rbg` match Phase IV section 12 *feature-order contract*.
    `edge_valid` has shape [40,18]. All fields are normalized to [0,1] except
    intentionally signed features (there are none in these radio tensors).
    Callers must document actual CQI calibration/proxy and reporting method.
    """
    report_tti: int
    ue_radio: torch.Tensor
    report_valid: torch.Tensor
    edge: torch.Tensor
    edge_valid: torch.Tensor
    pair: torch.Tensor
    rbg: torch.Tensor
    source_id: str

    def validate(self, current_tti: int, *, num_ues: int, num_rbgs: int):
        if type(self.report_tti) is not int or self.report_tti < 0 or self.report_tti > current_tti:
            raise ValueError('Future-dated or invalid radio report')
        if not self.source_id or not self.source_id.startswith('published:'):
            raise ValueError('Only explicitly identified published-report features are accepted')
        shapes = (
            (self.ue_radio, (num_ues, 4)),
            (self.report_valid, (num_ues,)),
            (self.edge, (num_ues, num_rbgs, 8)),
            (self.edge_valid, (num_ues, num_rbgs)),
            (self.pair, (num_rbgs, num_ues, num_ues, 4)),
            (self.rbg, (num_rbgs, 6)),
        )
        for tensor, shape in shapes:
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
                raise ValueError(f'Report feature has wrong shape, expected {shape}')
            if tensor.device.type != 'cpu':
                raise ValueError('Canonical feature provider must deliver CPU tensors')
        if self.report_valid.dtype != torch.bool or self.edge_valid.dtype != torch.bool:
            raise TypeError('Report validity masks must be boolean')
        for tensor in (self.ue_radio, self.edge, self.pair, self.rbg):
            if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
                raise ValueError('Nonfinite/nonfloating radio features')
            if bool((tensor < 0).any()) or bool((tensor > 1).any()):
                raise ValueError('Published radio feature is outside normalized range')
        if bool((self.edge_valid & ~self.report_valid[:, None]).any()):
            raise ValueError('Valid edge from UE without published report')
        if bool((self.ue_radio[~self.report_valid] != 0).any()) or bool((self.edge[~self.edge_valid] != 0).any()):
            raise ValueError('Invalid radio entries must be zero and masked')


@dataclass(frozen=True)
class Phase4CausalTensors:
    tti_index: int
    ue: torch.Tensor  # 40 x 16
    packet: torch.Tensor  # 40 x 4 x 14
    packet_valid: torch.Tensor  # 40 x 4 bool
    history: torch.Tensor  # 40 x 8 x 6
    history_valid: torch.Tensor  # 40 x 8 bool
    edge: torch.Tensor  # 40 x 18 x 8
    edge_valid: torch.Tensor  # 40 x 18 bool
    pair: torch.Tensor  # 18 x 40 x 40 x 4
    rbg: torch.Tensor  # 18 x 6
    global_features: torch.Tensor  # 12
    prefix: torch.Tensor  # 18 x 10 x 5, dynamic prefix populated by the actor
    ue_valid: torch.Tensor  # 40 bool
    eligible: torch.Tensor  # 40 bool
    radio_complete: bool
    report_tti: int | None
    radio_source_id: str | None

    def require_radio(self):
        if not self.radio_complete:
            raise RuntimeError('Missing report-derived radio features; this is NOT a trainable actor input')


class Phase4TensorBuilder:
    """Per-cell bounded history, one update per real TTI (not per prefix)."""

    def __init__(self, *, num_ues: int = 40, admitted_ues: Sequence[int] = (),
                 num_rbgs: int = 18, injection_ttis: int = 4096,
                 horizon_ttis: int = 4624, feedback_delay_ttis: int = 2):
        if type(num_ues) is not int or not 1 <= num_ues <= 40:
            raise ValueError('num_ues must be 1..40')
        if type(num_rbgs) is not int or num_rbgs != 18:
            raise ValueError('Phase IV initially has exactly 18 RBG actions')
        if type(injection_ttis) is not int or type(horizon_ttis) is not int or not 0 < injection_ttis < horizon_ttis:
            raise ValueError('Invalid cohort clock')
        ids = tuple(admitted_ues)
        if any(type(u) is not int or not 0 <= u < num_ues for u in ids) or len(set(ids)) != len(ids):
            raise ValueError('Invalid stable admitted UE list')
        if type(feedback_delay_ttis) is not int or feedback_delay_ttis < 1:
            raise ValueError('Invalid fixed HARQ feedback delay')
        self.feedback_delay_ttis = feedback_delay_ttis
        self.num_ues = num_ues
        self.num_rbgs = num_rbgs
        self.injection_ttis = injection_ttis
        self.horizon_ttis = horizon_ttis
        self.ids = ids
        self.reset()

    def reset(self):
        self._last_tti = -1
        self._hist: list[list[tuple[float, ...]]] = [[] for _ in range(self.num_ues)]
        self._arrival_ewma = [0.0] * self.num_ues
        self._success_ewma = [0.0] * self.num_ues
        self._eligible_history: list[list[int]] = [[] for _ in range(self.num_ues)]
        self._eligible_streak = [0] * self.num_ues
        self._prev_eligible = [False] * self.num_ues
        self._last_ue_offers = [0] * self.num_ues
        self._last_ue_timely = [0] * self.num_ues

    def build(self, *, public: PublicCellObservation, ledger: Phase4ObjectiveLedger,
              radio: PublishedRadioTensors | None = None,
              ue_lambdas: Sequence[float] | None = None,
              class_lambdas: Sequence[float] | None = None,
              last_granted_rbg_fraction: Mapping[int, float] | None = None) -> Phase4CausalTensors:
        t = public.tti_index
        if t != self._last_tti + 1 or not 0 <= t < self.horizon_ttis:
            raise ValueError('Feature history must advance exactly once per physical TTI')
        if ledger.num_ues != self.num_ues or ledger.last_tti != t:
            raise ValueError('Ledger must have consumed current-TTI public events')
        if ue_lambdas is None:
            ue_lambdas = [0.1] * self.num_ues
        if class_lambdas is None:
            class_lambdas = [0.1] * 3
        if len(ue_lambdas) != self.num_ues or len(class_lambdas) != 3 or any(
            not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
            for x in (*ue_lambdas, *class_lambdas)
        ):
            raise ValueError('Invalid frozen multipliers')
        if radio is not None:
            radio.validate(t, num_ues=self.num_ues, num_rbgs=self.num_rbgs)
        valid = torch.zeros(self.num_ues, dtype=torch.bool)
        valid[list(self.ids)] = True
        ue = torch.zeros(self.num_ues, 16)
        packet = torch.zeros(self.num_ues, 4, 14)
        packet_valid = torch.zeros(self.num_ues, 4, dtype=torch.bool)
        history = torch.zeros(self.num_ues, 8, 6)
        history_valid = torch.zeros(self.num_ues, 8, dtype=torch.bool)
        eligible = torch.zeros(self.num_ues, dtype=torch.bool)
        by_ue: dict[int, list] = {x: [] for x in self.ids}
        for flow in public.flows:
            if flow.ue_index not in by_ue:
                raise ValueError('Flow belongs to a padded/nonadmitted UE')
            by_ue[flow.ue_index].append(flow)
        grant = last_granted_rbg_fraction or {}
        for u in self.ids:
            flows = by_ue[u]
            unsent = sum(f.eligible_unsent_bytes for f in flows)
            inflight = sum(f.in_flight_unconfirmed_bytes for f in flows)
            packets = [p for f in flows for p in f.packets]
            packets.sort(key=lambda p: (float('inf') if p.deadline_tti is None else p.deadline_tti,
                                        p.arrival_tti, p.packet_id))
            waiting = harq_new_data_blocked(public, u)
            can_schedule = unsent > 0 and not waiting
            eligible[u] = can_schedule
            # Count *completed prior TTIs* of eligible-but-ungranted service;
            # t=0 has no earlier decision to count.
            if t > 0:
                if self._prev_eligible[u] and grant.get(u, 0.) <= 0.:
                    self._eligible_streak[u] = min(128, self._eligible_streak[u] + 1)
                elif grant.get(u,0.) > 0.:
                    self._eligible_streak[u] = 0
            self._prev_eligible[u] = bool(can_schedule)
            avail = self._eligible_history[u]
            avail.append(int(can_schedule))
            if len(avail) > 8:
                del avail[0]
            offered = ledger.offered_by_ue[u]
            timely = ledger.timely_by_ue[u]
            new_arrivals = offered - self._last_ue_offers[u]
            new_success = timely - self._last_ue_timely[u]
            if new_arrivals < 0 or new_success < 0:
                raise AssertionError('Original-demand counters are not monotonic')
            self._last_ue_offers[u] = offered
            self._last_ue_timely[u] = timely
            self._arrival_ewma[u] = .99 * self._arrival_ewma[u] + .01 * new_arrivals
            self._success_ewma[u] = .99 * self._success_ewma[u] + .01 * new_success
            ue[u, :9] = torch.tensor([
                _lb(unsent), _lb(inflight), _ln(len(packets)),
                _lb(self._arrival_ewma[u]), _lb(self._success_ewma[u]),
                sum(avail) / len(avail), self._eligible_streak[u] / 128,
                _lb(ledger.demand_debt_bytes(u)),
                0.,  # solo-SE comes ONLY from an actual published radio feature
            ])
            if radio is not None:
                ue[u, 8:12] = radio.ue_radio[u]
            signed_slack = 0.
            if packets and packets[0].deadline_tti is not None:
                signed_slack = _clamp((packets[0].deadline_tti - t) / 512, -1., 1.)
            ue[u, 12:] = torch.tensor([
                float(radio is None or not bool(radio.report_valid[u])),
                min(1., float(waiting) / 16.), signed_slack,
                ue_lambdas[u] / (1 + ue_lambdas[u]),
            ])
            # The HARQ process (if any) carrying each packet; one in-flight TB per packet.
            proc_of_packet = {span.packet_id: x for x in ue_harq(public, u) for span in x.reserved_ranges}
            for j, p in enumerate(packets[:4]):
                pk_class = ledger.class_by_flow[(u, p.flow_id)]
                proc = proc_of_packet.get(p.packet_id)
                active = proc is not None
                prefix_bytes = sum(x.eligible_unsent_bytes + x.in_flight_unconfirmed_bytes
                                   for x in packets[:j+1])
                slack = (0 if p.deadline_tti is None else (p.deadline_tti - t) / 512)
                vals = [
                    _lb(p.original_size_bytes), _lb(p.eligible_unsent_bytes),
                    _lb(p.in_flight_unconfirmed_bytes),
                    p.confirmed_bytes / p.original_size_bytes,
                    _clamp(slack, -1., 1.),
                    _clamp((t - p.arrival_tti) / 512),
                    _lb(prefix_bytes),
                    min(1., proc.attempts / 4.) if active else 0.,
                    min(1., max(0, t - (proc.feedback_ready_tti - self.feedback_delay_ttis)) / 16.) if active else 0.,
                    float(sum(x.eligible_unsent_bytes for x in packets[:j+1]) > 0),
                    float(pk_class == 0), float(pk_class == 1), float(pk_class == 2),
                    (j + 1) / 4,
                ]
                packet[u, j] = torch.tensor(vals)
                packet_valid[u, j] = True
            cqi = float(radio.ue_radio[u, 1]) if radio is not None and bool(radio.report_valid[u]) else 0.
            hist_row = (cqi, _lb(new_success), _lb(new_arrivals),
                        _clamp(grant.get(u, 0.)), min(1., public.nack_ues.count(u) / 16),
                        float(radio is not None and bool(radio.report_valid[u])))
            rows = self._hist[u]
            rows.append(hist_row)
            if len(rows) > 8:
                del rows[0]
            for j, x in enumerate(reversed(rows)):
                history[u, j] = torch.tensor(x)
                history_valid[u, j] = True
        edges = torch.zeros(self.num_ues, 18, 8)
        edge_valid = torch.zeros(self.num_ues, 18, dtype=torch.bool)
        pairs = torch.zeros(18, self.num_ues, self.num_ues, 4)
        rbgs = torch.zeros(18, 6)
        if radio is not None:
            edges = radio.edge.clone()
            edge_valid = radio.edge_valid.clone()
            pairs = radio.pair.clone()
            rbgs = radio.rbg.clone()
        active = len({f.ue_index for f in public.flows if f.backlog_bytes > 0})
        globally_eligible = sum(bool(x) for x in eligible)
        offered_bytes = sum(f.backlog_bytes for f in public.flows)
        glob = torch.tensor([
            _lb(offered_bytes), _lb(sum(f.in_flight_unconfirmed_bytes for f in public.flows)),
            active / 40, globally_eligible / 40,
            (float((rbgs[:, 2] > 0.5).sum().item()) / 18) if radio is not None else 0.,
            max(0, self.injection_ttis - t) / 4096,
            max(0, self.horizon_ttis - t) / 4624,
            float(t >= self.injection_ttis),
            *(v / (1. + v) for v in class_lambdas),
            _lb(sum(self._arrival_ewma)),
        ])
        self._last_tti = t
        return Phase4CausalTensors(
            tti_index=t, ue=ue, packet=packet, packet_valid=packet_valid,
            history=history, history_valid=history_valid, edge=edges,
            edge_valid=edge_valid, pair=pairs, rbg=rbgs, global_features=glob,
            prefix=torch.zeros(18, 10, 5), ue_valid=valid, eligible=eligible,
            radio_complete=radio is not None,
            report_tti=None if radio is None else radio.report_tti,
            radio_source_id=None if radio is None else radio.source_id,
        )
