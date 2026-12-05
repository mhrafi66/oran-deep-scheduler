"""Exact Phase IV original-demand completion and 43-cost accounting.

No radio, policy, hidden TB outcome, instantaneous throughput or guessed completion
enters this module. Only PUBLIC events from Phase4PacketWorld are accepted.
C1/C2/C3 are defined in original bits / 1e6; internal accumulation is exact bytes.

The three service classes MUST be explicitly mapped from flow IDs. A 5QI integer
is not silently guessed to be one of the paper's three research classes.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

from oran_scheduler.simulator.phase4_packet_world import (
    PacketEvent, PacketOffer, PacketLedgerRow,
)
from oran_scheduler.simulator.service_aware_traffic import FlowKey


SCALE_BITS = 1_000_000.0
TARGET_Q = 0.8
CLASS_MISS = (0.05, 0.10, 0.20)


@dataclass(frozen=True)
class ObjectiveIncrement:
    tti_index: int
    reward: float
    costs: tuple[float, ...]  # U original-demand service + three class miss constraints
    offered_bytes: int
    timely_bytes: int
    failed_bytes: int
    # Per-UE decomposition of the same event batch (bytes). Training-only post-barrier feedback for per-UE credit
    # assignment; never an actor input. sum(timely_by_ue) == timely_bytes, sum(failed_by_ue) == failed_bytes.
    timely_by_ue: tuple[int, ...] = ()
    failed_by_ue: tuple[int, ...] = ()

    def as_vector(self) -> tuple[float, ...]:
        return (self.reward, *self.costs)


@dataclass(frozen=True)
class ClosedCohort:
    reward: float
    costs: tuple[float, ...]
    offered_bytes: int
    timely_bytes: int
    failed_bytes: int
    original_packet_count: int
    offered_by_ue: tuple[int, ...]
    timely_by_ue: tuple[int, ...]
    offered_by_class: tuple[int, int, int]
    failed_by_class: tuple[int, int, int]
    # Bytes of packets forwarded to another cell at a handover (resolved there).
    handed_out_bytes: int = 0


class Phase4ObjectiveLedger:
    """Idempotence is forbidden: duplicate events are scientific errors, not ignored.

    ``offer_lookup`` contains only the original immutable public offer metadata.
    A caller may construct it from Phase4PacketWorld.records(); the records are
    public-confirmed, not hidden decode state. No model may receive the ledger.
    """

    def __init__(self, *, num_ues: int = 40,
                 class_by_flow: Mapping[FlowKey, int]):
        if type(num_ues) is not int or not 1 <= num_ues <= 40:
            raise ValueError('num_ues must be 1..40 (40 for full Phase IV)')
        if not isinstance(class_by_flow, Mapping) or not class_by_flow:
            raise ValueError('A nonempty explicit flow-to-class mapping is required')
        for key, cls in class_by_flow.items():
            if (not isinstance(key, tuple) or len(key) != 2
                    or type(key[0]) is not int or not 0 <= key[0] < num_ues
                    or not isinstance(key[1], str) or type(cls) is not int
                    or cls not in (0, 1, 2)):
                raise ValueError('Invalid flow key or class; classes must be 0,1,2')
        self.num_ues = num_ues
        self.class_by_flow = dict(class_by_flow)
        self.reset()

    def reset(self):
        self._seen: dict[int, PacketOffer] = {}
        self._outcome: dict[int, str] = {}
        self._last_tti = -1
        self._offered_ue = [0] * self.num_ues
        self._timely_ue = [0] * self.num_ues
        self._debt_ue = [0.0] * self.num_ues
        self._offered_class = [0] * 3
        self._failed_class = [0] * 3
        self._time_reward_bytes = 0
        self._time_fail_bytes = 0
        self._handed_out = 0

    @property
    def last_tti(self) -> int:
        return self._last_tti

    @property
    def offered_by_ue(self) -> tuple[int, ...]:
        return tuple(self._offered_ue)

    @property
    def timely_by_ue(self) -> tuple[int, ...]:
        return tuple(self._timely_ue)

    def demand_debt_bytes(self, ue: int) -> float:
        return self._debt_ue[ue]

    def accept(self, *, tti_index: int, events: Sequence[PacketEvent],
               offer_lookup: Mapping[int, PacketOffer]) -> ObjectiveIncrement:
        if type(tti_index) is not int or tti_index != self._last_tti + 1:
            raise ValueError('Objective events must arrive for every consecutive TTI')
        if not isinstance(offer_lookup, Mapping):
            raise TypeError('offer_lookup must be a mapping')
        # The event batch is validated first, including duplicate state transitions.
        # This prevents a malformed batch from partially contaminating the ledger.
        staged_seen = dict(self._seen)
        staged_outcome = dict(self._outcome)
        offered_ue = [0] * self.num_ues
        timely_ue = [0] * self.num_ues
        offered_cls = [0] * 3
        failed_cls = [0] * 3
        failed_ue = [0] * self.num_ues
        handed_out = 0
        for event in events:
            if not isinstance(event, PacketEvent) or event.tti != tti_index:
                raise ValueError('Invalid event or event TTI')
            if event.kind not in ('offered', 'overflow', 'confirmed_range',
                                  'timely_completed', 'failed', 'handed_out', 'handed_in'):
                raise ValueError('Unrecognized public packet event')
            ident = event.packet_id
            offer = offer_lookup.get(ident)
            if not isinstance(offer, PacketOffer) or offer.size_bytes != event.original_size_bytes:
                raise ValueError('Event does not match immutable original offer')
            if (not 0 <= offer.ue_index < self.num_ues
                    or (offer.ue_index, offer.flow_id) not in self.class_by_flow):
                raise ValueError('Unknown UE or flow class for original offer')
            ue = offer.ue_index
            k = self.class_by_flow[(ue, offer.flow_id)]
            if event.kind in ('offered', 'handed_in'):
                # A handed-in packet is new demand for this cell (it arrived
                # earlier, in another cell, so its arrival TTI is in the past).
                if ident in staged_seen or (offer.arrival_tti != tti_index if event.kind == 'offered'
                                            else offer.arrival_tti > tti_index or not offer.admitted):
                    raise ValueError('Duplicate or nonarrival offered event')
                staged_seen[ident] = offer
                offered_ue[ue] += offer.size_bytes
                offered_cls[k] += offer.size_bytes
            else:
                if ident not in staged_seen or staged_seen[ident] != offer:
                    raise ValueError('Packet event before immutable offer')
                if event.kind == 'confirmed_range':
                    # Range-level conservation remains Phase4PacketWorld's
                    # responsibility; no reward comes from partial confirmation.
                    if not 0 <= event.start < event.end <= offer.size_bytes:
                        raise ValueError('Invalid confirmed byte range')
                elif event.kind == 'timely_completed':
                    if ident in staged_outcome or event.decode_tti is None:
                        raise ValueError('Duplicate/invalid timely completion')
                    if (offer.deadline_tti is not None
                            and event.decode_tti > offer.deadline_tti):
                        raise ValueError('Timely completion is actually late')
                    staged_outcome[ident] = 'timely'
                    timely_ue[ue] += offer.size_bytes
                elif event.kind == 'failed':
                    if ident in staged_outcome:
                        raise ValueError('Duplicate original-packet failure')
                    staged_outcome[ident] = 'failed'
                    failed_cls[k] += offer.size_bytes
                    failed_ue[ue] += offer.size_bytes
                elif event.kind == 'handed_out':
                    # Forwarded to another cell, unresolved: resolved there, not here.
                    if ident in staged_outcome:
                        raise ValueError('Handover of a resolved packet')
                    staged_outcome[ident] = 'handed_out'
                    handed_out += offer.size_bytes
                elif event.kind == 'overflow':
                    if offer.admitted or offer.arrival_tti != tti_index:
                        raise ValueError('Overflow must be a nonadmitted arrival')
        # Commit after successful validation.
        self._seen = staged_seen
        self._outcome = staged_outcome
        self._last_tti = tti_index
        for i in range(self.num_ues):
            self._offered_ue[i] += offered_ue[i]
            self._timely_ue[i] += timely_ue[i]
            self._debt_ue[i] = max(0., self._debt_ue[i]+TARGET_Q*offered_ue[i]-timely_ue[i])
        for k in range(3):
            self._offered_class[k] += offered_cls[k]
            self._failed_class[k] += failed_cls[k]
        self._time_reward_bytes += sum(timely_ue)
        self._time_fail_bytes += sum(failed_cls)
        self._handed_out += handed_out
        costs = [8.0 * (TARGET_Q * offered_ue[i] - timely_ue[i]) / SCALE_BITS
                 for i in range(self.num_ues)]
        costs.extend(8.0 * (failed_cls[k] - CLASS_MISS[k] * offered_cls[k]) / SCALE_BITS
                     for k in range(3))
        return ObjectiveIncrement(
            tti_index=tti_index,
            reward=8.0 * sum(timely_ue) / SCALE_BITS,
            costs=tuple(costs),
            offered_bytes=sum(offered_ue),
            timely_bytes=sum(timely_ue),
            failed_bytes=sum(failed_cls),
            timely_by_ue=tuple(timely_ue),
            failed_by_ue=tuple(failed_ue),
        )

    def close(self, *, rows: Sequence[PacketLedgerRow]) -> ClosedCohort:
        rowmap = {row.offer.packet_id: row for row in rows}
        if len(rowmap) != len(rows) or set(rowmap) != set(self._seen):
            raise AssertionError('Packet record identity mismatch')
        if set(self._outcome) != set(self._seen):
            raise AssertionError('Unresolved original demand at cohort closure')
        for ident, row in rowmap.items():
            if row.offer != self._seen[ident]:
                raise AssertionError('Offer metadata changed during cohort')
            expected = ('timely' if row.timely_completion_ack_tti is not None else
                        'handed_out' if getattr(row, 'handed_out_tti', None) is not None else 'failed')
            if expected != self._outcome[ident] or (expected == 'failed'
                    and row.failed_original_tti is None):
                raise AssertionError('Event ledger and packet state disagree')
            if row.timely_completion_ack_tti is not None and (
                row.final_decode_tti is None or
                (row.offer.deadline_tti is not None
                 and row.final_decode_tti > row.offer.deadline_tti)
            ):
                raise AssertionError('Timely credit violates decode deadline')
        offered = sum(self._offered_ue)
        timely = sum(self._timely_ue)
        failed = sum(self._failed_class)
        if offered != timely + failed + self._handed_out:
            raise AssertionError('Offered != timely + failed (+ handed-out) original bytes')
        cost = [8.0 * (TARGET_Q * self._offered_ue[i] - self._timely_ue[i]) / SCALE_BITS
                for i in range(self.num_ues)]
        cost += [8.0 * (self._failed_class[k] - CLASS_MISS[k] * self._offered_class[k]) / SCALE_BITS
                 for k in range(3)]
        return ClosedCohort(
            reward=8.0 * timely / SCALE_BITS,
            costs=tuple(cost),
            offered_bytes=offered, timely_bytes=timely, failed_bytes=failed,
            original_packet_count=len(rows),
            offered_by_ue=tuple(self._offered_ue),
            timely_by_ue=tuple(self._timely_ue),
            offered_by_class=tuple(self._offered_class),
            failed_by_class=tuple(self._failed_class),
            handed_out_bytes=self._handed_out,
        )


class Phase4DualController:
    """Primal-dual bookkeeping: values are frozen until a closed-cohort update.

    The application is responsible for obtaining four FRESH, independently
    simulated, complete evaluation cohorts at the declared update boundary.
    No artificial claim of feasibility or automated policy optimization here.
    """

    def __init__(self, *, num_cells: int = 1, num_ues: int = 40,
                 initial: float = 0.1, lr: float = 0.01, maximum: float = 20.0):
        if type(num_cells) is not int or num_cells < 1:
            raise ValueError('num_cells must be positive')
        if type(num_ues) is not int or not 1 <= num_ues <= 40:
            raise ValueError('num_ues must be 1..40')
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not isfinite(v)
               for v in (initial, lr, maximum)) or not (0 <= initial <= maximum and lr > 0 and maximum > 0):
            raise ValueError('Invalid dual hyperparameters')
        self.num_cells = num_cells
        self.num_ues = num_ues
        self._lambda = [[float(initial)] * (num_ues + 3) for _ in range(num_cells)]
        self.lr = float(lr)
        self.maximum = float(maximum)
        self.version = 0
        self._used_cohort_ids: set[tuple[int, str]] = set()

    def initialize_frozen(self, prices, *, version: int = 0) -> None:
        """Load externally checkpointed per-cell prices BEFORE a world reset.

        A fresh one-cell controller belongs to each physical cell.  Its world
        takes a snapshot at reset and rejects any later version change. This
        method is intentionally one-shot: the training driver cannot quietly
        replace prices during an open physical cohort.
        """
        if self.version != 0 or self._used_cohort_ids or getattr(self, '_initialized_external', False):
            raise RuntimeError('Frozen prices may only be initialized once on a fresh controller')
        if type(version) is not int or version < 0:
            raise ValueError('Dual version must be a nonnegative integer')
        if len(prices) != self.num_cells:
            raise ValueError('External duals must include exactly one row per physical cell')
        copied = []
        for row in prices:
            if len(row) != self.num_ues + 3:
                raise ValueError('Expected 40 user and three class price components')
            if any(not isinstance(x, (float, int)) or isinstance(x, bool)
                   or not isfinite(x) or not 0. <= x <= self.maximum for x in row):
                raise ValueError('Frozen duals must be finite and within [0,maximum]')
            copied.append([float(x) for x in row])
        self._lambda = copied
        self.version = version
        self._initialized_external = True

    def snapshot(self) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(values) for values in self._lambda)

    def scalarize(self, cell_id: int, increment: ObjectiveIncrement) -> float:
        lambdas = self._lambda[cell_id]
        if len(increment.costs) != len(lambdas):
            raise ValueError('Objective and multiplier dimensions disagree')
        return increment.reward - sum(x * c for x, c in zip(lambdas, increment.costs))

    def update_closed(self, *, fresh_cohorts_by_cell: Sequence[Sequence[ClosedCohort]],
                      cohort_ids_by_cell: Sequence[Sequence[str]],
                      minimum_fresh: int = 4) -> tuple[tuple[float, ...], ...]:
        if len(fresh_cohorts_by_cell) != self.num_cells or len(cohort_ids_by_cell) != self.num_cells:
            raise ValueError('A separate cohort group and ID list is required per cell')
        new_values: list[list[float]] = []
        for cell, cohorts in enumerate(fresh_cohorts_by_cell):
            ids = cohort_ids_by_cell[cell]
            if len(ids) != len(cohorts) or any(not isinstance(i, str) or not i.strip() for i in ids):
                raise ValueError('Every closed evaluation cohort needs a provenance ID')
            if len(set(ids)) != len(ids) or any((cell, ident) in self._used_cohort_ids for ident in ids):
                raise ValueError('Repeated cohort identifier is not a fresh evaluation episode')
            if len(cohorts) < minimum_fresh:
                raise ValueError('Insufficient complete fresh evaluation cohorts')
            n = self.num_ues + 3
            if any(not isinstance(x, ClosedCohort) or len(x.costs) != n for x in cohorts):
                raise ValueError('Invalid closed cohort dimensions')
            avg = [sum(x.costs[j] for x in cohorts) / len(cohorts) for j in range(n)]
            new_values.append([min(self.maximum, max(0.0, old + self.lr * violation))
                               for old, violation in zip(self._lambda[cell], avg)])
        self._lambda = new_values
        for cell, ids in enumerate(cohort_ids_by_cell):
            self._used_cohort_ids.update((cell, ident) for ident in ids)
        self.version += 1
        return self.snapshot()
