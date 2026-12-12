"""Shared packet-level EDF packing, independent of tensor/PHY runtime."""
from __future__ import annotations
from typing import TYPE_CHECKING, Sequence
from .qos_flows import FlowKey
from .packets import harq_free_process, harq_retry_process

if TYPE_CHECKING:
    from .nr_grants import SizedNRGrant
    from .packets import PublicCellObservation

def edf_flow_packer(public: PublicCellObservation,
                    sized: Sequence[SizedNRGrant]) -> dict[FlowKey, int]:
    """Deterministic, work-conserving EDF flow packing on PUBLIC unsent bytes.

    Within a flow, the existing packet-world assigns bytes FIFO; fixed PDB per
    flow makes its FIFO an EDF ordering. Across flows, choose the earliest
    public packet deadline (arrival/ID for ties). Retransmits reuse the same
    original flow-plan quantities; this function does not move their ranges.
    """
    result: dict[FlowKey, int] = {}
    for item in sized:
        ue = item.plan.ue_index
        cap = item.payload_capacity_bytes
        proc = harq_retry_process(public, ue)
        if proc is None and harq_free_process(public, ue) is None:
            raise ValueError('Cannot pack new bytes during hidden HARQ feedback')
        if proc is not None:
            plan = dict(proc.planned_flow_bytes)
            if sum(plan.values()) > cap:
                raise ValueError('Retry grant cannot preserve original payload')
            result.update(plan)
            continue
        # Merge packets across flows. Sorting only the first packet of each
        # flow wrongly serves A(deadline=100) ahead of B(deadline=6).
        packets = [(packet, flow.key) for flow in public.flows if flow.ue_index == ue
                   for packet in flow.packets if packet.eligible_unsent_bytes > 0]
        packets.sort(key=lambda x: (float('inf') if x[0].deadline_tti is None
                                    else x[0].deadline_tti,
                                    x[0].arrival_tti, x[0].packet_id, x[1]))
        for packet, key in packets:
            amount = min(cap, packet.eligible_unsent_bytes)
            if amount:
                result[key] = result.get(key, 0) + amount
                cap -= amount
            if cap == 0:
                break
    return result
