"""Round 3 opt-in, single-cell Phase IV physical-TTI environment.

The deployed actor receives only ``Phase4WorldState`` (public packet state,
causal feature tensors, public HARQ reservations). The trusted simulator is
responsible for publishing CSI, finalizing a single PHY link decision and
executing the Round-1 original-byte packet world. The legacy Nokia PPO path is
not modified.

For PPO, a *complete* multi-stage allocation trace is one real TTI, not one TTI
per prefix; the mixed-boundary GAE helper is in phase4_trace.py. This module
provides a stable interface for future actors, but does not itself train PPO.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_packet_world import (
    Phase4PacketWorld, PublicCellObservation, PublicTTIExecution,
)
from oran_scheduler.simulator.phase4_objective import (
    Phase4ObjectiveLedger, ObjectiveIncrement, ClosedCohort, Phase4DualController,
)
from oran_scheduler.simulator.phase4_observation import (
    Phase4TensorBuilder, Phase4CausalTensors, PublishedRadioTensors,
)
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_nr_grants import (
    NRGrantAssembler, PlannedNRGrant, SizedNRGrant, WholeGrantLink,
)
from oran_scheduler.simulator.service_aware_traffic import FlowKey, FlowPacketArrival


@dataclass(frozen=True)
class Phase4CohortConfig:
    injection_ttis: int = 4096
    max_deadline_ttis: int = 512
    max_ack_delay_ttis: int = 16
    tti_duration_s: float = 0.0005

    def __post_init__(self):
        if (type(self.injection_ttis) is not int or self.injection_ttis < 1
                or type(self.max_deadline_ttis) is not int or self.max_deadline_ttis < 1
                or type(self.max_ack_delay_ttis) is not int or self.max_ack_delay_ttis < 1):
            raise ValueError('Invalid cohort injection, deadline or ACK horizon')
        if type(self.tti_duration_s) is not float or abs(self.tti_duration_s - .0005) > 1e-12:
            raise ValueError('This Phase IV PHY requires a consistent 0.5 ms physical TTI')

    @property
    def total_ttis(self) -> int:
        return self.injection_ttis + self.max_deadline_ttis + self.max_ack_delay_ttis


@dataclass(frozen=True)
class PublicHARQReservation:
    ue_index: int
    rbgs: tuple[int, ...]
    mcs_index: int
    num_layers: int
    payload_capacity_bytes: int


@dataclass(frozen=True)
class Phase4WorldState:
    tti_index: int
    packets: PublicCellObservation
    tensors: Phase4CausalTensors
    retry_reservations: tuple[PublicHARQReservation, ...]
    dual_version: int
    # No true channel, private decode outcome, oracle SINR or future RNG.

    def require_training_ready(self):
        self.tensors.require_radio()


@dataclass(frozen=True)
class Phase4WorldTransition:
    tti_index: int
    state: Phase4WorldState
    reward: float
    costs: tuple[float, ...]
    requested_allocation: CellAllocation
    scheduled: PublicTTIExecution
    next_state: Phase4WorldState | None
    terminated: bool
    prefix_count: int
    dual_version: int

    @property
    def reward_and_costs(self) -> tuple[float, ...]:
        return (self.reward, *self.costs)


# The PHY callback is trusted simulator code. It MUST use report-based
# freeze_transmitter_from_report -> decode_frozen_plan ->
# finalize_causal_whole_grant_links in a generated-channel run.
WholeLinkProvider = Callable[[PublicCellObservation, DownlinkSchedulingDecision,
                              tuple[PublicHARQReservation, ...]], Mapping[int, WholeGrantLink]]
RadioProvider = Callable[[PublicCellObservation], PublishedRadioTensors | None]


def edf_flow_packer(public: PublicCellObservation,
                    sized: Sequence[SizedNRGrant]) -> dict[FlowKey, int]:
    """Deterministic, work-conserving EDF flow packing on PUBLIC unsent bytes.

    Within a flow, the existing packet-world assigns bytes FIFO; fixed PDB per
    flow makes its FIFO an EDF ordering. Across flows, choose the earliest
    public packet deadline (arrival/ID for ties). Retransmits reuse the same
    original flow-plan quantities; this function does not move their ranges.
    """
    result: dict[FlowKey, int] = {}
    harq = {p.ue_index: p for p in public.harq}
    for item in sized:
        ue = item.plan.ue_index
        cap = item.payload_capacity_bytes
        proc = harq.get(ue)
        if proc is not None:
            if proc.state != 'retransmit':
                raise ValueError('Cannot pack new bytes during hidden HARQ feedback')
            plan = dict(proc.planned_flow_bytes)
            if sum(plan.values()) > cap:
                raise ValueError('Retry grant cannot preserve original payload')
            result.update(plan)
            continue
        flows = [f for f in public.flows if f.ue_index == ue and f.eligible_unsent_bytes]
        flows.sort(key=lambda f: (
            min((float('inf') if p.deadline_tti is None else p.deadline_tti,
                 p.arrival_tti, p.packet_id) for p in f.packets
                if p.eligible_unsent_bytes > 0),
            f.flow_id,
        ))
        for flow in flows:
            amount = min(cap, flow.eligible_unsent_bytes)
            if amount:
                result[flow.key] = amount
                cap -= amount
            if cap == 0:
                break
    return result


class Phase4TrainingWorld:
    """A single locally scheduled cell; batch/joint-world coupling is Round 4.

    ``step`` returns C1/C2/C3 event increments at the exact t of the public
    events (ACKs, original offers and failures). They can be known before the
    action at this TTI; this is an explicit event-time convention, not oracle
    PHY feedback or reward for a partial TB. Actions still affect future TTI
    rewards via actual delivery/ACKs. No gamma discount is implied.
    """

    def __init__(self, *, packet_world: Phase4PacketWorld,
                 grants: NRGrantAssembler,
                 class_by_flow: Mapping[FlowKey, int],
                 link_provider: WholeLinkProvider,
                 radio_provider: RadioProvider | None = None,
                 config: Phase4CohortConfig = Phase4CohortConfig(),
                 admitted_ues: Sequence[int] | None = None,
                 dual: Phase4DualController | None = None,
                 require_radio_for_step: bool = True):
        if not isinstance(packet_world, Phase4PacketWorld) or not isinstance(grants, NRGrantAssembler):
            raise TypeError('Use Phase4PacketWorld and NRGrantAssembler')
        if grants.bandwidth.num_rbgs != 18 or (
            (grants.bandwidth.num_prbs, grants.bandwidth.rbg_size_prbs, grants.bandwidth.bwp_start_prb)
            not in ((18, 1, 0), (273, 16, 0))
        ):
            raise ValueError('Phase IV requires 18x1 or 273 PRB / Type-0 16-PRB group geometry')
        if packet_world.num_ues != 40:
            raise ValueError('Phase IV full-pool environment requires 40 stable UE slots')
        if packet_world.feedback_delay_ttis > config.max_ack_delay_ttis:
            raise ValueError('Feedback delay exceeds configured drain')
        if not callable(link_provider) or (radio_provider is not None and not callable(radio_provider)):
            raise TypeError('Invalid PHY/report callback')
        for spec in packet_world._specs.values():
            if spec.expiry_policy != 'drop':
                raise ValueError('Phase IV completion training requires drop-on-expiry flows')
            if spec.pdb_ttis is None or spec.pdb_ttis > config.max_deadline_ttis:
                raise ValueError('Phase IV requires finite bounded packet deadlines')
        if set(class_by_flow) != set(packet_world._specs):
            raise ValueError('Every configured flow needs exactly one class')
        if dual is not None and (dual.num_cells != 1 or dual.num_ues != packet_world.num_ues):
            raise ValueError('Dual shape mismatches one-cell physical world')
        if type(require_radio_for_step) is not bool:
            raise ValueError('require_radio_for_step must be boolean')
        self.require_radio_for_step = require_radio_for_step
        self._dual_version_at_reset: int | None = None
        self.packet_world = packet_world
        self.grants = grants
        self.config = config
        self.link_provider = link_provider
        self.radio_provider = radio_provider
        self.dual = dual or Phase4DualController(num_ues=40)
        self.objective = Phase4ObjectiveLedger(num_ues=40, class_by_flow=class_by_flow)
        self.features = Phase4TensorBuilder(
            num_ues=40,
            admitted_ues=tuple(sorted({x[0] for x in class_by_flow})) if admitted_ues is None else admitted_ues,
            injection_ttis=config.injection_ttis,
            horizon_ttis=config.total_ttis,
            feedback_delay_ttis=packet_world.feedback_delay_ttis,
        )
        self._public: Phase4WorldState | None = None
        self._increment: ObjectiveIncrement | None = None
        self._grant_by_ue: dict[int, PublicHARQReservation] = {}
        self._last_grant_fractions: dict[int, float] = {}
        self.closed: ClosedCohort | None = None

    def _accept_public(self, public: PublicCellObservation) -> Phase4WorldState:
        if self._dual_version_at_reset != self.dual.version:
            raise RuntimeError('Dual multipliers changed before cohort closure')
        if self.objective.last_tti != public.tti_index - 1:
            raise RuntimeError('Missing or repeated public event boundary')
        # Training-only records() exposes only immutable offers and CONFIRMED
        # state; it does not contain the hidden decode result.
        offers = {row.offer.packet_id: row.offer for row in self.packet_world.records()}
        self._increment = self.objective.accept(
            tti_index=public.tti_index, events=public.new_public_events,
            offer_lookup=offers,
        )
        public_ues = {p.ue_index for p in public.harq}
        self._grant_by_ue = {u: g for u, g in self._grant_by_ue.items() if u in public_ues}
        retry = tuple(self._grant_by_ue[p.ue_index] for p in public.harq
                      if p.state == 'retransmit' and p.ue_index in self._grant_by_ue)
        # A pending process without a known original physical grant cannot be
        # silently reinterpreted as a new TB.
        for p in public.harq:
            if p.ue_index not in self._grant_by_ue:
                raise RuntimeError('Missing physical grant metadata for pending HARQ process')
        radio = self.radio_provider(public) if self.radio_provider else None
        if radio is not None and retry:
            # Public NACK reservations are now fixed. Their reserved RBGs
            # are unavailable to *new data*, before an actor sees any mask.
            band_features = radio.rbg.clone()
            edge_features = radio.edge.clone()
            for reservation in retry:
                for rbg in reservation.rbgs:
                    band_features[rbg, 2] = 0.
                    band_features[rbg, 3] = min(1., float(band_features[rbg, 3])
                                                     + reservation.num_layers / 16.)
                    band_features[rbg, 4] = min(1., float(band_features[rbg, 4]) + 1. / 8.)
                    edge_features[:, rbg, 7] = 0.
            radio = replace(radio, rbg=band_features, edge=edge_features)
        lambdas = self.dual.snapshot()[0]
        tensors = self.features.build(
            public=public, ledger=self.objective,
            radio=radio, ue_lambdas=lambdas[:40], class_lambdas=lambdas[40:],
            last_granted_rbg_fraction=self._last_grant_fractions,
        )
        return Phase4WorldState(public.tti_index, public, tensors, retry, self.dual.version)

    def reset(self, *, initial_arrivals: Sequence[FlowPacketArrival] = (),
              seed: int | None = None) -> Phase4WorldState:
        self.packet_world.reset(seed=seed)
        self.objective.reset()
        self.features.reset()
        self._grant_by_ue = {}
        self._last_grant_fractions = {}
        self.closed = None
        self._dual_version_at_reset = self.dual.version
        public = self.packet_world.begin_tti(tti_index=0, arrivals=initial_arrivals)
        self._public = self._accept_public(public)
        return self._public

    @property
    def state(self) -> Phase4WorldState:
        if self._public is None:
            raise RuntimeError('reset() must be called first')
        return self._public

    def step(self, *, decision: DownlinkSchedulingDecision,
             next_arrivals: Sequence[FlowPacketArrival] = (),
             prefix_count: int = 0) -> Phase4WorldTransition:
        if self._public is None or self._increment is None or self.closed is not None:
            raise RuntimeError('No open physical TTI')
        if self.dual.version != self._dual_version_at_reset:
            raise RuntimeError('Dual multipliers changed within current cohort')
        if self.require_radio_for_step:
            self._public.require_training_ready()
        if type(prefix_count) is not int or prefix_count < 0:
            raise ValueError('prefix_count must be nonnegative')
        if not isinstance(decision, DownlinkSchedulingDecision):
            raise TypeError('A final DownlinkSchedulingDecision is required')
        t = self._public.tti_index
        if next_arrivals and t + 1 >= self.config.injection_ttis:
            raise ValueError('Exogenous arrivals are prohibited during the drain')
        if len(decision.queue_ue_by_candidate) > 10:
            raise ValueError('At most ten selected candidates')
        if len(set(u for u in decision.queue_ue_by_candidate if u >= 0)) != len(
                [u for u in decision.queue_ue_by_candidate if u >= 0]):
            raise ValueError('Duplicate selected physical UE identity')
        if decision.allocation.num_user_slots > 8 or decision.allocation.num_rbgs != 18:
            raise ValueError('Phase IV permits <=8 slots x 18 RBGs')
        if any(u >= 40 or u < -1 for u in decision.queue_ue_by_candidate):
            raise ValueError('Invalid full-pool UE mapping')
        # This trusted provider may inspect current H ONLY inside actual decode.
        # Actor API has only the public state above; it cannot receive the
        # selected whole-link result before submitting the final action.
        links = self.link_provider(self._public.packets, decision,
                                   self._public.retry_reservations)
        planned = self.grants.plan(
            allocation=decision.allocation,
            queue_ue_by_candidate=decision.queue_ue_by_candidate,
            whole_links=links,
        )
        sized = self.grants.size(planned)
        new_grants: dict[int, PublicHARQReservation] = {}
        by_ue = {p.ue_index: p for p in self._public.packets.harq}
        for sized_grant in sized:
            p = sized_grant.plan
            if p.ue_index >= 40 or not bool(self._public.tensors.ue_valid[p.ue_index]):
                raise ValueError('Scheduled UE is not in the stable admitted pool')
            if p.ue_index in by_ue:
                process = by_ue[p.ue_index]
                if process.state != 'retransmit':
                    raise ValueError('Cannot schedule UE awaiting feedback')
                previous = self._grant_by_ue[p.ue_index]
                if (p.assigned_rbgs != previous.rbgs or p.num_layers != previous.num_layers
                        or p.mcs_index != previous.mcs_index
                        or sized_grant.payload_capacity_bytes != previous.payload_capacity_bytes):
                    raise ValueError('HARQ retry must preserve RBGs, rank, MCS and TB size')
            else:
                if not bool(self._public.tensors.eligible[p.ue_index]):
                    raise ValueError('New TB for UE without eligible unsent bytes')
                new_grants[p.ue_index] = PublicHARQReservation(
                    p.ue_index, p.assigned_rbgs, p.mcs_index,
                    p.num_layers, sized_grant.payload_capacity_bytes,
                )
        retry_rbgs = set()
        for reservation in self._public.retry_reservations:
            if reservation.ue_index in [s.plan.ue_index for s in sized]:
                retry_rbgs.update(reservation.rbgs)
        for sized_grant in sized:
            if (sized_grant.plan.ue_index not in by_ue
                    and retry_rbgs.intersection(sized_grant.plan.assigned_rbgs)):
                raise ValueError('New data cannot share a retransmission RBG')
        if decision.planned_flow_bytes is None:
            flows = edf_flow_packer(self._public.packets, sized)
        else:
            flows = dict(decision.planned_flow_bytes)
        # Underlying Round 1 world checks exact HARQ packet-range identity and
        # planned payload / capacity before touching RNG or packet state.
        execution = self.packet_world.execute_tti(
            transport_blocks=tuple(s.to_downlink_tb() for s in sized),
            planned_flow_bytes=flows,
        )
        self._grant_by_ue.update(new_grants)
        self._last_grant_fractions = {
            p.ue_index: len(p.assigned_rbgs) / 18 for p in planned
        }
        old = self._public
        inc = self._increment
        terminated = t + 1 == self.config.total_ttis
        if terminated:
            self.closed = self.objective.close(rows=self.packet_world.records())
            self._public = None
            self._increment = None
            nxt = None
        else:
            public = self.packet_world.begin_tti(
                tti_index=t + 1, arrivals=next_arrivals,
            )
            self._public = self._accept_public(public)
            nxt = self._public
        return Phase4WorldTransition(
            tti_index=t, state=old, reward=inc.reward,
            costs=inc.costs,
            requested_allocation=CellAllocation(
                decision.allocation.candidate_by_user_slot.detach().cpu().clone()),
            scheduled=execution, next_state=nxt,
            terminated=terminated, prefix_count=prefix_count,
            dual_version=old.dual_version,
        )
