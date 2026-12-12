"""Time-domain shortlist: which UEs a cell considers in a slot.

Real MAC schedulers do not look at every connected UE in every slot. They first
pick a short candidate list (limited by PDCCH capacity and by processing time),
then share the RBGs among those candidates. Pending HARQ retransmissions always
get a place on the list, because a retransmission that is skipped wastes the
soft-combining gain and delays the packet.
"""
from __future__ import annotations

from collections.abc import Sequence

from oran_scheduler.simulator.phase4_training_world import Phase4WorldState

SHORTLIST_SIZE = 10     # candidates per cell and slot (the anchor paper's |U|)


def shortlist_with_required_retries(state: Phase4WorldState, ranked_local_ues: Sequence[int]) -> tuple[int, ...]:
    """Up to ``SHORTLIST_SIZE`` local UEs: HARQ retransmissions first, then ``ranked_local_ues`` in order.

    A UE waiting for a retransmission is listed even if it may not receive new data this slot.
    """
    if not isinstance(state, Phase4WorldState):
        raise TypeError('expected a Phase4WorldState')
    admitted = state.tensors.ue_valid
    retry = tuple(int(x.ue_index) for x in state.retry_reservations)
    proposed = tuple(ranked_local_ues)
    if len(retry) != len(set(retry)) or len(retry) > SHORTLIST_SIZE:
        raise ValueError(f'the HARQ retransmissions do not fit in {SHORTLIST_SIZE} shortlist places')
    if any(type(u) is not int or not 0 <= u < 40 or not bool(admitted[u]) for u in (*retry, *proposed)):
        raise ValueError('the shortlist contains an invalid or non-admitted local UE')
    if len(proposed) != len(set(proposed)):
        raise ValueError('a UE appears twice in the ranking')
    return tuple((list(retry) + [u for u in proposed if u not in retry])[:SHORTLIST_SIZE])
