"""Phase IV opt-in causal packet / stop-and-wait HARQ world (Round 1).

This is a correctness-first alternative to the existing diagnostic queue/HARQ
path.  It does not modify the original Nokia PPO or diagnostic modules.

One local cell. By default one outstanding transport block per UE (stop and
wait); with ``harq_processes=N`` a UE may have up to N transport blocks in
flight, one new or retransmitted TB per UE per TTI, a ready retransmission
first (see :func:`harq_new_data_blocked`). A packet never has more than one TB
in flight, so its bytes are still confirmed in order; a UE with several
packets fills its processes from different packets. With
``rlc_segmentation=True`` (off by default) a packet is instead cut into
segments like an RLC SDU: several segments of one packet may be in flight on
different HARQ processes at once, ACKs may confirm them out of order, and the
bytes of a segment whose HARQ process gives up are resent first (RLC ARQ). The
packet completes when every byte is ACKed. One attempt outcome per
TB; soft combining, if any, is applied by the link layer through the TB error
rate. Physical link adaptation is supplied externally.
Private decode results never modify public packet state before the ACK/NACK
becomes due.  All original packet bytes and ranges have immutable identities.

Protocol: begin_tti(t, arrivals) -> read PublicCellObservation -> execute_tti(...).
A new begin_tti publishes feedback from completed earlier transmissions.
Do not expose world internals to a deployed actor; pass only the returned
PublicCellObservation.  Event and ledger access are for accounting/training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
from oran_scheduler.utils.event_rng import event_uniform
from typing import Callable, Mapping, Sequence

from oran_scheduler.simulator.service_aware_traffic import (
    FlowKey, FlowPacketArrival, QoSFlowSpec,
)
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB


def _merge_interval(intervals: list, start: int, end: int) -> list:
    """Sorted, disjoint [start, end) intervals with one more interval merged in."""
    out, s, e = [], start, end
    for a, b in intervals:
        if b < s or a > e:
            out.append((a, b))
        else:
            s, e = min(a, s), max(b, e)
    out.append((s, e))
    return sorted(out)


def _remove_interval(intervals: list, start: int, end: int) -> list:
    """Remove [start, end), which must lie inside one of the intervals."""
    for i, (a, b) in enumerate(intervals):
        if a <= start and end <= b:
            pieces = [(a, start)] if a < start else []
            pieces += [(end, b)] if end < b else []
            return intervals[:i] + pieces + intervals[i + 1:]
    raise AssertionError("Segment is not inside a resendable gap")


@dataclass(frozen=True)
class PacketOffer:
    packet_id: int
    origin_cell_id: int
    ue_index: int
    flow_id: str
    five_qi: int
    size_bytes: int
    arrival_tti: int
    deadline_tti: int | None
    admitted: bool


@dataclass(frozen=True)
class PacketRange:
    packet_id: int
    start: int
    end: int  # exclusive, original packet byte offsets

    @property
    def size_bytes(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class PacketEvent:
    tti: int
    packet_id: int
    kind: str  # offered, overflow, confirmed_range, timely_completed, failed, handed_out, handed_in
    original_size_bytes: int
    start: int = 0
    end: int = 0
    decode_tti: int | None = None


@dataclass(frozen=True)
class ArrivedFeedback:
    """One receiver message. Identity is independent of ACK versus NACK."""
    cohort_seed: int
    cell: int
    ue: int
    sent_tti: int
    attempt: int
    ranges: tuple[PacketRange, ...]
    due_tti: int
    ack: bool

    def __post_init__(self):
        ints=(self.cohort_seed,self.cell,self.ue,self.sent_tti,self.attempt,self.due_tti)
        if any(type(v) is not int or v<0 for v in ints) or type(self.ack) is not bool:
            raise ValueError("Invalid feedback fields")
        if self.attempt<1 or self.due_tti<=self.sent_tti or not isinstance(self.ranges,tuple) or not self.ranges:
            raise ValueError("Invalid HARQ event clock or manifest")
        if any(not isinstance(r,PacketRange) or any(type(x) is not int for x in (r.packet_id,r.start,r.end))
               or r.packet_id<0 or not 0<=r.start<r.end for r in self.ranges):
            raise ValueError("Invalid immutable packet byte range")

    @property
    def identity(self):
        # At most one transmitted TB per UE and slot. Compare the entire
        # payload separately so corrupt byte ranges cannot create a new ID.
        return self.cohort_seed, self.cell, self.ue, self.sent_tti


@dataclass(frozen=True)
class PublicPacket:
    packet_id: int
    flow_id: str
    original_size_bytes: int
    confirmed_bytes: int
    eligible_unsent_bytes: int
    in_flight_unconfirmed_bytes: int
    arrival_tti: int
    deadline_tti: int | None
    failed_original: bool


@dataclass(frozen=True)
class PublicFlow:
    ue_index: int
    flow_id: str
    five_qi: int
    backlog_bytes: int
    eligible_unsent_bytes: int
    in_flight_unconfirmed_bytes: int
    packets: tuple[PublicPacket, ...]

    @property
    def key(self) -> FlowKey:
        return self.ue_index, self.flow_id


@dataclass(frozen=True)
class PublicHARQ:
    ue_index: int
    attempts: int
    max_transmissions: int
    feedback_ready_tti: int
    state: str  # awaiting_feedback or retransmit
    payload_capacity_bytes: int
    planned_flow_bytes: tuple[tuple[FlowKey, int], ...]
    # Manifest is public: the transmitter knows the exact byte ranges it sent.
    # It does NOT include the hidden decode result.
    reserved_ranges: tuple[PacketRange, ...] = ()
    process_id: int = 0
    last_attempt_tti: int = -1


@dataclass(frozen=True)
class PublicCellObservation:
    tti_index: int
    flows: tuple[PublicFlow, ...]
    harq: tuple[PublicHARQ, ...]
    total_backlog_bytes: int
    new_public_events: tuple[PacketEvent, ...]
    # Public HARQ feedback identifiers, emitted only when feedback matures.
    nack_ues: tuple[int, ...] = ()
    arrived_feedback: tuple[ArrivedFeedback, ...] = ()
    harq_processes: int = 1


def ue_harq(public: PublicCellObservation, ue: int) -> tuple[PublicHARQ, ...]:
    """The UE's pending HARQ processes, in process order."""
    return tuple(p for p in public.harq if p.ue_index == ue)


def harq_retry_process(public: PublicCellObservation, ue: int) -> PublicHARQ | None:
    """The process the UE must retransmit this TTI, if any (oldest ready NACK first)."""
    ready = [p for p in public.harq if p.ue_index == ue and p.state == 'retransmit']
    return min(ready, key=lambda p: (p.last_attempt_tti, p.process_id)) if ready else None


def harq_free_process(public: PublicCellObservation, ue: int) -> int | None:
    """Lowest free HARQ process id of the UE, or None if all are busy."""
    used = {p.process_id for p in public.harq if p.ue_index == ue}
    return next((k for k in range(public.harq_processes) if k not in used), None)


def harq_new_data_blocked(public: PublicCellObservation, ue: int) -> bool:
    """True if the UE cannot receive a NEW transport block this TTI.

    Either it has a retransmission ready (its one TB this TTI is that retry)
    or all its HARQ processes await feedback. With one process this is the
    old stop-and-wait rule: any pending process blocks new data.
    """
    return harq_retry_process(public, ue) is not None or harq_free_process(public, ue) is None


@dataclass(frozen=True)
class PublicTTIExecution:
    tti_index: int
    scheduled_tb_count: int
    scheduled_capacity_bytes: int
    scheduled_original_payload_bytes: int
    # Intentionally no decoded/success/BLER-outcome field.


@dataclass(frozen=True)
class PacketLedgerRow:
    offer: PacketOffer
    confirmed_bytes: int
    timely_completion_ack_tti: int | None
    final_decode_tti: int | None
    failed_original_tti: int | None
    late_completion_ack_tti: int | None
    handed_out_tti: int | None = None


@dataclass(frozen=True)
class HandedPacket:
    """An unfinished packet forwarded between cells at a handover (original size and deadline kept)."""
    flow_id: str
    original_size_bytes: int
    confirmed_bytes: int
    arrival_tti: int
    deadline_tti: int | None


class HandoverTransfer:
    """Packets of one UE in transit from its source cell to its target cell.

    The source cell's packet world fills it (``handover_out``): the queue at
    the handover, then every packet that arrives for the UE while it is
    detached (the source keeps receiving downlink data until the path switch
    and forwards it, as in 3GPP Xn handover). The target cell's packet world
    empties it at ``import_tti`` (``handover_in``). Nothing is lost: the source
    ledger closes these packets as ``handed_out`` and the target ledger opens
    them as ``handed_in`` with the original size, arrival and deadline.
    """

    def __init__(self, import_tti: int):
        self.import_tti = import_tti
        self.packets: list[HandedPacket] = []
        self.imported = False


@dataclass
class _Packet:
    offer: PacketOffer
    confirmed_end: int = 0
    reserved_end: int = 0
    timely_completion_ack_tti: int | None = None
    final_decode_tti: int | None = None
    failed_original_tti: int | None = None
    late_completion_ack_tti: int | None = None
    dropped: bool = False
    handed_out_tti: int | None = None
    # rlc_segmentation only: ACKed byte intervals (possibly out of order), their total, and the gaps
    # below reserved_end whose HARQ process gave up (to be resent before new bytes).
    acked: list = field(default_factory=list)
    acked_bytes: int = 0
    holes: list = field(default_factory=list)


@dataclass
class _PendingTB:
    ue: int
    capacity: int
    manifest: tuple[PacketRange, ...]
    flow_plan: tuple[tuple[FlowKey, int], ...]
    attempts: int
    feedback_ready_tti: int
    last_attempt_tti: int
    decoded_private: bool
    ready_retransmit: bool = False


class Phase4PacketWorld:
    """Owns ALL packet identities and one-UE-at-a-time HARQ for one cell.

    The public observation is an immutable value snapshot.  An actor must not
    reference `_packets`, `_pending`, the private RNG, or the world object.
    """

    def __init__(self, *, num_ues: int, flows: Sequence[QoSFlowSpec],
                 origin_cell_id: int = 0, seed: int = 0,
                 feedback_delay_ttis: int = 2, max_transmissions: int = 3,
                 harq_processes: int = 1, rlc_segmentation: bool = False):
        for name, val, lower in (("num_ues", num_ues, 1),
                                 ("harq_processes", harq_processes, 1),
                                 ("origin_cell_id", origin_cell_id, 0),
                                 ("seed", seed, 0),
                                 ("feedback_delay_ttis", feedback_delay_ttis, 1),
                                 ("max_transmissions", max_transmissions, 1)):
            if type(val) is not int or val < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        if type(rlc_segmentation) is not bool:
            raise ValueError("rlc_segmentation must be a bool")
        specs = tuple(flows)
        if not specs:
            raise ValueError("At least one flow is required")
        self._specs: dict[FlowKey, QoSFlowSpec] = {}
        for spec in specs:
            if not isinstance(spec, QoSFlowSpec) or spec.ue_index >= num_ues:
                raise ValueError("Invalid flow / UE")
            if spec.key in self._specs:
                raise ValueError("Duplicate flow key")
            self._specs[spec.key] = spec
        self.num_ues = num_ues
        self.origin_cell_id = origin_cell_id
        self.feedback_delay_ttis = feedback_delay_ttis
        self.max_transmissions = max_transmissions
        self.harq_processes = harq_processes
        self.rlc_segmentation = rlc_segmentation
        self._seed = seed
        self.reset()

    def reset(self, *, seed: int | None = None):
        if seed is not None:
            if type(seed) is not int or seed < 0:
                raise ValueError("seed must be a nonnegative integer")
            self._seed = seed
        self._rng = random.Random(self._seed)
        self._scenario_conditioner = None
        self._packets: dict[int, _Packet] = {}
        self._by_flow: dict[FlowKey, dict[int,None]] = {k: {} for k in self._specs}
        self._unsettled = {}
        # (UE, HARQ process id) -> outstanding transport block.
        self._pending: dict[tuple[int, int], _PendingTB] = {}
        self._next_id = 0
        self._last_executed_tti = -1
        self._active_tti: int | None = None
        self._events: list[PacketEvent] = []
        self._new_events: list[PacketEvent] = []
        self._new_nack_ues: list[int] = []
        self._seen_feedback = {}
        self._arrived = []
        self._observation: PublicCellObservation | None = None
        self._attempt_count = self._ack_count = self._nack_count = 0
        # Handover (all empty unless TemporalWorld runs with fidelity.handover):
        # UE -> transfer to fill at the next boundary / while detached, and
        # UE -> transfer to import at its import TTI.
        self._handover_out: dict[int, HandoverTransfer] = {}
        self._forwarding: dict[int, HandoverTransfer] = {}
        self._handover_in: dict[int, HandoverTransfer] = {}
        self.handed_in_bytes = self.handed_out_bytes = 0

    def _emit(self, event: PacketEvent):
        self._events.append(event)
        self._new_events.append(event)

    def _unresolved(self, p: _Packet) -> bool:
        return (p.timely_completion_ack_tti is None and p.failed_original_tti is None
                and p.handed_out_tti is None)

    def _acked(self, p: _Packet) -> int:
        """Confirmed bytes of ``p`` (all ACKed bytes with RLC segmentation, else the in-order prefix)."""
        return p.acked_bytes if self.rlc_segmentation else p.confirmed_end

    def _complete(self, p: _Packet) -> bool:
        return self._acked(p) == p.offer.size_bytes

    def _in_flight(self, p: _Packet) -> int:
        if self.rlc_segmentation:
            return p.reserved_end - p.acked_bytes - sum(b - a for a, b in p.holes)
        return p.reserved_end - p.confirmed_end

    def _public_backlog(self, p: _Packet) -> int:
        return 0 if p.dropped else p.offer.size_bytes - self._acked(p)

    def _has_pending_span(self, packet_id: int) -> bool:
        return any(any(s.packet_id == packet_id for s in proc.manifest)
                   for proc in self._pending.values())

    def _release(self, proc: _PendingTB):
        if self.rlc_segmentation:
            # The bytes go back to the packet as a gap; the next TB resends them first.
            for span in proc.manifest:
                p = self._packets[span.packet_id]
                if span.end > p.reserved_end or any(a < span.end and span.start < b for a, b in p.acked):
                    raise AssertionError("Released segment was never reserved or is already ACKed")
                p.holes = _merge_interval(p.holes, span.start, span.end)
            return
        for span in proc.manifest:
            p = self._packets[span.packet_id]
            if p.reserved_end != span.end or p.confirmed_end != span.start:
                raise AssertionError("HARQ reserved ranges diverged from original bytes")
            p.reserved_end = p.confirmed_end

    def _confirm(self, proc: _PendingTB, *, ack_tti: int):
        for span in proc.manifest:
            p = self._packets[span.packet_id]
            if self.rlc_segmentation:
                if (p.dropped or span.end > p.reserved_end
                        or any(a < span.end and span.start < b for a, b in p.acked + p.holes)):
                    raise AssertionError("ACK manifest differs from reserved original bytes")
                p.acked = _merge_interval(p.acked, span.start, span.end)
                p.acked_bytes += span.size_bytes
                p.confirmed_end = p.acked[0][1] if p.acked[0][0] == 0 else 0
            else:
                if p.dropped or p.confirmed_end != span.start or p.reserved_end != span.end:
                    raise AssertionError("ACK manifest differs from reserved original bytes")
                p.confirmed_end = span.end
                p.reserved_end = span.end
            self._emit(PacketEvent(ack_tti, span.packet_id, "confirmed_range",
                                   p.offer.size_bytes, span.start, span.end,
                                   proc.last_attempt_tti))
            if self._complete(p):
                self._by_flow[(p.offer.ue_index,p.offer.flow_id)].pop(span.packet_id,None)
                self._unsettled.pop(span.packet_id,None)
                p.final_decode_tti = proc.last_attempt_tti
                on_time = (p.offer.deadline_tti is None or
                           proc.last_attempt_tti <= p.offer.deadline_tti)
                if on_time and self._unresolved(p):
                    p.timely_completion_ack_tti = ack_tti
                    self._emit(PacketEvent(ack_tti, span.packet_id, "timely_completed",
                                           p.offer.size_bytes, decode_tti=proc.last_attempt_tti))
                elif not on_time and self._unresolved(p):
                    self._fail(p, ack_tti)
                if not on_time:
                    p.late_completion_ack_tti = ack_tti
        # Confirmed portions are known only now; pending record is removed by caller.

    def _fail(self, p: _Packet, at_tti: int):
        if not self._unresolved(p):
            return
        self._unsettled.pop(p.offer.packet_id,None)
        p.failed_original_tti = at_tti
        self._emit(PacketEvent(at_tti, p.offer.packet_id, "failed",
                               p.offer.size_bytes))
        if self._specs[(p.offer.ue_index, p.offer.flow_id)].expiry_policy == "drop":
            p.dropped = True
            self._by_flow[(p.offer.ue_index,p.offer.flow_id)].pop(p.offer.packet_id,None)

    def _process_due_feedback(self, tti: int):
        for key, proc in tuple(sorted(self._pending.items())):
            if proc.ready_retransmit:
                # A public NACK already arrived. The actor may skip a retry,
                # but that must NEVER keep an expired packet unresolved forever.
                # This decision uses public deadline/state, not private decode.
                expiry_now = any(
                    self._packets[s.packet_id].offer.deadline_tti is not None
                    and tti > self._packets[s.packet_id].offer.deadline_tti
                    for s in proc.manifest
                )
                if expiry_now:
                    self._release(proc)
                    del self._pending[key]
                continue
            if tti < proc.feedback_ready_tti:
                continue
            self._apply_feedback(self._message(proc), tti)

    def _message(self, proc):
        return ArrivedFeedback(self._seed, self.origin_cell_id, proc.ue,
                               proc.last_attempt_tti, proc.attempts, proc.manifest,
                               proc.feedback_ready_tti, proc.decoded_private)

    def _pending_key(self, ue, sent_tti):
        """Key of the UE's process whose last attempt was sent at ``sent_tti`` (one TB per UE per TTI)."""
        return next((k for k, proc in self._pending.items()
                     if k[0] == ue and proc.last_attempt_tti == sent_tti), None)

    def _check_feedback(self, event, boundary):
        if not isinstance(event, ArrivedFeedback) or type(event.ack) is not bool:
            raise ValueError("Malformed arrived feedback")
        known = self._seen_feedback.get(event.identity)
        if known is not None:
            if known != event:
                raise ValueError("Contradictory duplicate HARQ message")
            return False
        key = self._pending_key(event.ue, event.sent_tti)
        proc = None if key is None else self._pending[key]
        if (proc is None or proc.ready_retransmit or boundary != event.due_tti
                or event != self._message(proc)):
            raise ValueError("Unknown, premature or inconsistent HARQ message")
        return True

    def _apply_feedback(self, event, boundary):
        if not self._check_feedback(event, boundary):
            return
        key = self._pending_key(event.ue, event.sent_tti)
        proc = self._pending[key]
        if event.ack:
            self._confirm(proc, ack_tti=boundary)
            self._ack_count += 1
            del self._pending[key]
        else:
            self._nack_count += 1
            self._new_nack_ues.append(event.ue)
            expired = any(
                self._packets[s.packet_id].offer.deadline_tti is not None
                and boundary > self._packets[s.packet_id].offer.deadline_tti
                and self._specs[(event.ue, self._packets[s.packet_id].offer.flow_id)].expiry_policy == "drop"
                for s in proc.manifest)
            if proc.attempts >= self.max_transmissions or expired:
                self._release(proc)
                del self._pending[key]
            else:
                proc.ready_retransmit = True
        self._seen_feedback[event.identity] = event
        self._arrived.append(event)

    def _expire(self, tti: int):
        for ident in tuple(self._unsettled):
            p = self._packets[ident]
            if (not p.offer.admitted or not self._unresolved(p)
                    or p.offer.deadline_tti is None or tti <= p.offer.deadline_tti):
                continue
            # Do not infer the private decode result from an unresolved TB.
            if self._has_pending_span(p.offer.packet_id):
                continue
            self._fail(p, tti)

    def begin_tti(self, *, tti_index: int,
                  arrivals: Sequence[FlowPacketArrival] = (), arrived_feedback: Sequence[ArrivedFeedback] = ()) -> PublicCellObservation:
        if type(tti_index) is not int or tti_index != self._last_executed_tti + 1:
            raise ValueError("Physical TTIs must be consecutive starting from zero")
        if self._active_tti is not None:
            raise RuntimeError("Cannot begin new TTI before executing the current TTI")
        events = tuple(arrivals)
        for e in events:
            if not isinstance(e, FlowPacketArrival) or e.key not in self._specs:
                raise ValueError("Invalid arrival; must match configured flow")
        self._new_events = []
        self._new_nack_ues = []
        received = tuple(arrived_feedback)
        # Validate the whole external batch before changing packet/HARQ state.
        for event in received:
            self._check_feedback(event, tti_index)
        self._arrived = []
        for event in received:
            self._apply_feedback(event, tti_index)
        self._process_due_feedback(tti_index)
        self._expire(tti_index)
        if self._handover_out or self._forwarding or self._handover_in:
            self._apply_handovers(tti_index)
        for e in events:
            spec = self._specs[e.key]
            outstanding = sum(self._public_backlog(self._packets[i])
                              for i in self._by_flow[e.key])
            if e.ue_index in self._forwarding:
                # Detached UE: its queue is the forwarded backlog.
                outstanding += sum(h.original_size_bytes - h.confirmed_bytes
                                   for h in self._forwarding[e.ue_index].packets if h.flow_id == e.flow_id)
            admitted = (spec.max_queue_bytes is None or
                        outstanding + e.size_bytes <= spec.max_queue_bytes)
            ident = self._next_id
            self._next_id += 1
            offer = PacketOffer(ident, self.origin_cell_id, e.ue_index,
                                e.flow_id, spec.five_qi, e.size_bytes, tti_index,
                                None if spec.pdb_ttis is None else tti_index + spec.pdb_ttis - 1,
                                admitted)
            p = _Packet(offer)
            self._packets[ident] = p
            if admitted:
                self._by_flow[e.key][ident]=None
                self._unsettled[ident]=None
            self._emit(PacketEvent(tti_index, ident, "offered", e.size_bytes))
            if not admitted:
                p.failed_original_tti = tti_index
                p.dropped = True
                self._emit(PacketEvent(tti_index, ident, "overflow", e.size_bytes))
                self._emit(PacketEvent(tti_index, ident, "failed", e.size_bytes))
            elif e.ue_index in self._forwarding:
                # The UE is detached (handover in progress): forward to the target.
                self._hand_out(p, self._forwarding[e.ue_index], tti_index)
        self._active_tti = tti_index
        self._observation = self._build_observation(tti_index)
        return self._observation

    # ----- handover -------------------------------------------------------------
    def handover_out(self, ue: int, transfer: HandoverTransfer):
        """Detach ``ue`` at the next boundary: forward its queue, then its new arrivals, into ``transfer``.

        HARQ processes in flight are abandoned and their bytes forwarded
        unconfirmed (the target resends them; lossless handover with PDCP data
        forwarding). Feedback already due at that boundary is applied first.
        """
        if not 0 <= ue < self.num_ues or ue in self._handover_out or ue in self._forwarding:
            raise ValueError('Invalid or repeated handover of a UE slot')
        self._handover_out[ue] = transfer

    def handover_in(self, ue: int, transfer: HandoverTransfer):
        """Attach ``ue`` at ``transfer.import_tti`` with the packets forwarded to it."""
        if not 0 <= ue < self.num_ues or ue in self._handover_in:
            raise ValueError('Invalid or repeated handover into a UE slot')
        if any(p.offer.ue_index == ue for i in self._unsettled for p in (self._packets[i],)):
            raise ValueError('Target UE slot still holds unresolved packets')
        self._handover_in[ue] = transfer

    def _hand_out(self, p: _Packet, transfer: HandoverTransfer, tti: int):
        o = p.offer
        transfer.packets.append(HandedPacket(o.flow_id, o.size_bytes, p.confirmed_end, o.arrival_tti, o.deadline_tti))
        p.handed_out_tti = tti
        p.reserved_end = p.confirmed_end
        p.holes = []
        self._by_flow[(o.ue_index, o.flow_id)].pop(o.packet_id, None)
        self._unsettled.pop(o.packet_id, None)
        self.handed_out_bytes += o.size_bytes
        self._emit(PacketEvent(tti, o.packet_id, "handed_out", o.size_bytes))

    def _apply_handovers(self, tti: int):
        for ue, transfer in tuple(self._forwarding.items()):
            if tti >= transfer.import_tti:
                del self._forwarding[ue]
        for ue, transfer in sorted(self._handover_out.items()):
            for key in [k for k in self._pending if k[0] == ue]:
                self._release(self._pending.pop(key))
            for key in self._by_flow:
                if key[0] != ue:
                    continue
                for ident in tuple(self._by_flow[key]):
                    p = self._packets[ident]
                    if self._unresolved(p) and not p.dropped:
                        self._hand_out(p, transfer, tti)
                    else:
                        self._by_flow[key].pop(ident, None)
            if tti < transfer.import_tti:
                self._forwarding[ue] = transfer
        self._handover_out = {}
        for ue, transfer in sorted(self._handover_in.items()):
            if tti < transfer.import_tti:
                continue
            if tti != transfer.import_tti or transfer.imported:
                raise RuntimeError('Handover import missed its TTI')
            transfer.imported = True
            del self._handover_in[ue]
            for h in transfer.packets:
                key = (ue, h.flow_id)
                if key not in self._specs:
                    raise ValueError('Target slot has no flow of the handed-over kind')
                ident = self._next_id
                self._next_id += 1
                offer = PacketOffer(ident, self.origin_cell_id, ue, h.flow_id, self._specs[key].five_qi,
                                    h.original_size_bytes, h.arrival_tti, h.deadline_tti, True)
                p = _Packet(offer, confirmed_end=h.confirmed_bytes, reserved_end=h.confirmed_bytes)
                if self.rlc_segmentation and h.confirmed_bytes:
                    p.acked, p.acked_bytes = [(0, h.confirmed_bytes)], h.confirmed_bytes
                self._packets[ident] = p
                self._by_flow[key][ident] = None
                self._unsettled[ident] = None
                self.handed_in_bytes += h.original_size_bytes
                self._emit(PacketEvent(tti, ident, "handed_in", h.original_size_bytes))
                if h.deadline_tti is not None and tti > h.deadline_tti:
                    self._fail(p, tti)    # expired while the UE was detached

    def _sendable(self, p: _Packet) -> int:
        """Bytes of ``p`` a new TB may take.

        Legacy rule: none while one of its TBs is in flight (multi-process). With RLC segmentation:
        the gaps to resend plus the bytes never sent.
        """
        if self.rlc_segmentation:
            # PDCP discard: once a dropping flow's deadline has passed, no new segment of the packet goes
            # out. Segments already in flight still resolve (one decoded by the deadline can complete it on
            # time); then the packet fails at the next boundary, as in the legacy rule.
            tti = self._active_tti
            if (tti is not None and p.offer.deadline_tti is not None and tti > p.offer.deadline_tti
                    and self._specs[(p.offer.ue_index, p.offer.flow_id)].expiry_policy == "drop"):
                return 0
            return sum(b - a for a, b in p.holes) + p.offer.size_bytes - p.reserved_end
        if self.harq_processes > 1 and p.reserved_end > p.confirmed_end:
            return 0
        return p.offer.size_bytes - p.reserved_end

    def _build_observation(self, tti: int) -> PublicCellObservation:
        flow_views = []
        for key, spec in self._specs.items():
            packets = []
            for ident in self._by_flow[key]:
                p = self._packets[ident]
                if p.dropped or self._complete(p):
                    continue
                packets.append(PublicPacket(
                    p.offer.packet_id, p.offer.flow_id, p.offer.size_bytes,
                    self._acked(p), self._sendable(p),
                    self._in_flight(p),
                    p.offer.arrival_tti, p.offer.deadline_tti,
                    p.failed_original_tti is not None,
                ))
            flow_views.append(PublicFlow(
                spec.ue_index, spec.flow_id, spec.five_qi,
                sum(p.original_size_bytes - p.confirmed_bytes for p in packets),
                sum(p.eligible_unsent_bytes for p in packets),
                sum(p.in_flight_unconfirmed_bytes for p in packets),
                tuple(packets),
            ))
        statuses = tuple(
            PublicHARQ(ue, proc.attempts, self.max_transmissions,
                       proc.feedback_ready_tti,
                       "retransmit" if proc.ready_retransmit else "awaiting_feedback",
                       proc.capacity, proc.flow_plan, proc.manifest, pid, proc.last_attempt_tti)
            for (ue, pid), proc in sorted(self._pending.items())
        )
        return PublicCellObservation(
            tti, tuple(flow_views), statuses,
            sum(f.backlog_bytes for f in flow_views), tuple(self._new_events),
            tuple(self._new_nack_ues), tuple(self._arrived), self.harq_processes,
        )

    def _new_manifest(self, key: FlowKey, requested: int) -> tuple[PacketRange, ...]:
        spans = []
        remaining = requested
        for ident in self._by_flow[key]:
            p = self._packets[ident]
            if p.dropped or self._complete(p):
                continue
            if self.rlc_segmentation:
                if not self._sendable(p):
                    continue
                # Gaps first (RLC retransmissions go before new data), then never-sent bytes.
                for a, b in p.holes + [(p.reserved_end, p.offer.size_bytes)]:
                    take = min(b - a, remaining)
                    if take:
                        spans.append(PacketRange(ident, a, a + take))
                        remaining -= take
                    if remaining == 0:
                        break
                if remaining == 0:
                    break
                continue
            available = self._sendable(p)
            take = min(available, remaining)
            if take:
                spans.append(PacketRange(ident, p.reserved_end, p.reserved_end + take))
                remaining -= take
            if remaining == 0:
                break
        if remaining:
            raise ValueError("Planned flow bytes exceed eligible unsent bytes")
        return tuple(spans)

    def execute_tti(self, *, transport_blocks: Sequence[DownlinkTB],
                    planned_flow_bytes: Mapping[FlowKey, int]) -> PublicTTIExecution:
        if self._active_tti is None:
            raise RuntimeError("Call begin_tti first")
        if not isinstance(planned_flow_bytes, Mapping):
            raise TypeError("planned_flow_bytes must be a mapping")
        if not isinstance(transport_blocks, (tuple, list)):
            raise TypeError("transport_blocks must be a tuple or list")
        by_ue: dict[int, DownlinkTB] = {}
        for tb in transport_blocks:
            if not isinstance(tb, DownlinkTB) or tb.ue_index >= self.num_ues:
                raise ValueError("Invalid transport block")
            if tb.ue_index in by_ue:
                raise ValueError("Only one TB per UE per TTI is supported")
            by_ue[tb.ue_index] = tb
        plans: dict[int, dict[FlowKey, int]] = {}
        for key, amount in planned_flow_bytes.items():
            if key not in self._specs or type(amount) is not int or amount < 0:
                raise ValueError("Invalid planned flow payload")
            if amount:
                plans.setdefault(key[0], {})[key] = amount
        for ue, plan in plans.items():
            if ue not in by_ue or sum(plan.values()) > by_ue[ue].payload_capacity_bytes:
                raise ValueError("Planned flow payload exceeds TB capacity")
        new_manifests: dict[int, tuple[PacketRange, ...]] = {}
        retry_key: dict[int, tuple[int, int]] = {}
        new_key: dict[int, tuple[int, int]] = {}
        for ue, tb in by_ue.items():
            plan = tuple(sorted(plans.get(ue, {}).items()))
            mine = {k: proc for k, proc in self._pending.items() if k[0] == ue}
            ready = [k for k, proc in mine.items() if proc.ready_retransmit]
            if ready:
                # A ready retransmission takes the UE's one TB this TTI (oldest NACK first).
                key = min(ready, key=lambda k: (mine[k].last_attempt_tti, k[1]))
                proc = mine[key]
                if tb.payload_capacity_bytes != proc.capacity or plan != proc.flow_plan:
                    raise ValueError("Retransmission must preserve capacity and exact flow payload")
                retry_key[ue] = key
            else:
                free = next((k for k in range(self.harq_processes) if (ue, k) not in mine), None)
                if free is None:
                    raise ValueError("UE waiting for HARQ feedback")
                new_key[ue] = (ue, free)
                spans = tuple(span for key, amount in plan
                              for span in self._new_manifest(key, amount))
                new_manifests[ue] = spans
        # All validation above precedes ALL reservations and random draws.
        for ue, spans in new_manifests.items():
            for span in spans:
                p = self._packets[span.packet_id]
                if self.rlc_segmentation and span.start < p.reserved_end:
                    p.holes = _remove_interval(p.holes, span.start, span.end)
                    continue
                if p.reserved_end != span.start:
                    raise AssertionError("Manifest overlaps existing packet reservation")
                p.reserved_end = span.end
        scheduled = original_payload = 0
        tti = self._active_tti
        for tb in transport_blocks:
            scheduled += tb.payload_capacity_bytes
            success_private = event_uniform(self._seed, "decode", self.origin_cell_id,
                                            tb.ue_index, tti) >= tb.tbler
            if self._scenario_conditioner is not None:
                success_private = self._scenario_conditioner(self.origin_cell_id, tb.ue_index, tti,
                                                           tb.tbler, success_private)
            proc = self._pending.get(retry_key[tb.ue_index]) if tb.ue_index in retry_key else None
            if proc:
                proc.attempts += 1
                proc.feedback_ready_tti = tti + self.feedback_delay_ttis
                proc.last_attempt_tti = tti
                proc.decoded_private = success_private
                proc.ready_retransmit = False
                original_payload += sum(s.size_bytes for s in proc.manifest)
            elif new_manifests[tb.ue_index]:
                manifest = new_manifests[tb.ue_index]
                original_payload += sum(s.size_bytes for s in manifest)
                self._pending[new_key[tb.ue_index]] = _PendingTB(
                    tb.ue_index, tb.payload_capacity_bytes, manifest,
                    tuple(sorted(plans.get(tb.ue_index, {}).items())),
                    1, tti + self.feedback_delay_ttis, tti,
                    success_private)
            self._attempt_count += 1
        self._last_executed_tti = tti
        self._active_tti = None
        return PublicTTIExecution(tti, len(transport_blocks), scheduled, original_payload)

    def event_offers(self, events):
        """Immutable public metadata for the current boundary, O(events)."""
        return {e.packet_id: self._packets[e.packet_id].offer for e in events}

    def records(self) -> tuple[PacketLedgerRow, ...]:
        """Publicly confirmed ledger only; no latent TB success flags."""
        return tuple(PacketLedgerRow(p.offer, self._acked(p),
                                     p.timely_completion_ack_tti, p.final_decode_tti,
                                     p.failed_original_tti, p.late_completion_ack_tti,
                                     p.handed_out_tti)
                     for p in self._packets.values())

    def events(self) -> tuple[PacketEvent, ...]:
        return tuple(self._events)

    def totals(self) -> dict[str, int]:
        rows = self.records()
        offered = sum(r.offer.size_bytes for r in rows)
        timely = sum(r.offer.size_bytes for r in rows
                     if r.timely_completion_ack_tti is not None)
        failed = sum(r.offer.size_bytes for r in rows
                     if r.failed_original_tti is not None)
        handed_out = sum(r.offer.size_bytes for r in rows if r.handed_out_tti is not None)
        unresolved = sum(r.offer.size_bytes for r in rows
                         if r.timely_completion_ack_tti is None
                         and r.failed_original_tti is None and r.handed_out_tti is None)
        if offered != timely + failed + handed_out + unresolved:
            raise AssertionError("Original demand ledger is not reconciled")
        return dict(offered_original_bytes=offered, timely_original_bytes=timely,
                    failed_original_bytes=failed, unresolved_original_bytes=unresolved,
                    handed_out_original_bytes=handed_out,
                    acknowledged_unique_bytes=sum(r.confirmed_bytes for r in rows),
                    attempts=self._attempt_count, acks=self._ack_count,
                    nacks=self._nack_count, pending_harq=len(self._pending))


class Phase4PacketCellRunner:
    """Thin integration of the causal packet world with existing NR grant sizing.

    Policy and link callbacks receive PublicCellObservation, NOT world state.
    A future Phase IV PPO environment will use this same finalization route.
    """

    def __init__(self, *, world: Phase4PacketWorld, grants, policy: Callable,
                 link_provider: Callable, flow_packer: Callable | None = None):
        from oran_scheduler.simulator.service_aware_nr_grants import NRGrantAssembler
        if not isinstance(world, Phase4PacketWorld) or not isinstance(grants, NRGrantAssembler):
            raise TypeError("world and grants must be Phase4PacketWorld and NRGrantAssembler")
        for callback in (policy, link_provider):
            if not callable(callback):
                raise TypeError("policy/link_provider must be callable")
        self.world = world
        self.grants = grants
        self.policy = policy
        self.link_provider = link_provider
        self.flow_packer = flow_packer

    def step(self, *, tti_index: int, arrivals: Sequence[FlowPacketArrival] = ()):
        from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
        observation = self.world.begin_tti(tti_index=tti_index, arrivals=arrivals)
        decision = self.policy(observation)
        if not isinstance(decision, DownlinkSchedulingDecision):
            raise TypeError("Policy must return DownlinkSchedulingDecision")
        links = self.link_provider(observation, decision)
        tbs = self.grants.build(allocation=decision.allocation,
                                queue_ue_by_candidate=decision.queue_ue_by_candidate,
                                whole_links=links)
        if decision.planned_flow_bytes is not None:
            planned = decision.planned_flow_bytes
        elif self.flow_packer is not None:
            planned = self.flow_packer(observation, decision, tbs)
        else:
            raise ValueError("No packet-flow plan provided")
        execution = self.world.execute_tti(transport_blocks=tbs,
                                            planned_flow_bytes=planned)
        return observation, execution
