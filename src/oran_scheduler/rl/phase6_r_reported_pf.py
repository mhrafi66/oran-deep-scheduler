"""Report-only, single-user proportional-fair (SU-PF) evaluation reference.

This is NOT the original Nokia PF-Greedy MU-MIMO scheduler: one UE per RBG,
reported ideal-SVD spectral efficiency, and a public-ACK throughput history.
The only inputs are public packet state and *previously published* CSI scores.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class PublicACKPFHistory:
    """EMA credit in public ACK-confirmed original bytes per TTI."""
    num_ues: int = 2
    alpha: float = 0.10
    floor: float = 1.0
    packet_owner: dict[int, int] = field(default_factory=dict)
    averages: list[float] = field(default_factory=list)
    last_tti: int = -1

    def __post_init__(self):
        if self.num_ues < 1 or not 0 < self.alpha <= 1 or self.floor <= 0:
            raise ValueError('Invalid SU-PF history configuration')
        if not self.averages:
            self.averages = [self.floor] * self.num_ues
        if len(self.averages) != self.num_ues:
            raise ValueError('Invalid per-UE history shape')

    def accept(self, public: Any) -> None:
        t = int(public.tti_index)
        if t <= self.last_tti:
            raise ValueError('Cannot count public ACK events twice or out of order')
        if self.last_tti != -1 and t != self.last_tti + 1:
            raise ValueError('Missing public physical TTI')
        # Packet ownership is learned from public queues, NEVER private decode.
        for flow in public.flows:
            u = int(flow.ue_index)
            if not 0 <= u < self.num_ues:
                raise ValueError('Out-of-range queue owner')
            for packet in flow.packets:
                p = int(packet.packet_id)
                if p in self.packet_owner and self.packet_owner[p] != u:
                    raise ValueError('Changed packet owner')
                self.packet_owner[p] = u
        confirmed = [0.0] * self.num_ues
        for event in public.new_public_events:
            if event.kind != 'confirmed_range':
                continue
            p = int(event.packet_id)
            if p not in self.packet_owner:
                raise ValueError('ACK precedes public packet ownership observation')
            confirmed[self.packet_owner[p]] += float(event.end - event.start)
        for u in range(self.num_ues):
            self.averages[u] = ((1-self.alpha) * self.averages[u]
                                + self.alpha * confirmed[u])
        self.last_tti = t


def reported_su_pf_allocation(
    *, public: Any, eligible: torch.Tensor, reported_scores: torch.Tensor,
    retry_reservations: tuple[Any, ...], history: PublicACKPFHistory,
    max_rbgs_per_new_ue: int = 9,
) -> torch.Tensor:
    """Return [8,18] candidate-slot matrix (-1 = unused).

    Index u is stable local UE ID; scorer sees only published values. Public
    retransmission reservations have priority, preserving their original RBGs.
    No new TB is allowed for a UE awaiting HARQ feedback or retrying.
    """
    n = history.num_ues
    if reported_scores.shape != (n,18) or eligible.shape != (n,):
        raise ValueError('Expected public [UE,18] score and [UE] eligibility')
    if eligible.dtype != torch.bool or not bool(torch.isfinite(reported_scores).all()):
        raise ValueError('Invalid published CSI/eligibility')
    if bool((reported_scores < 0).any()):
        raise ValueError('Negative score')
    if not 1 <= max_rbgs_per_new_ue <= 18:
        raise ValueError('Invalid per-UE RBG cap')
    action = torch.full((8,18), -1, dtype=torch.long, device=reported_scores.device)
    reserved: set[int] = set()
    retransmitting: set[int] = set()
    for retry in retry_reservations:
        u = int(retry.ue_index)
        if not 0 <= u < n or u in retransmitting:
            raise ValueError('Invalid or duplicate HARQ reservation')
        retransmitting.add(u)
        for r in retry.rbgs:
            r = int(r)
            if not 0 <= r < 18 or r in reserved:
                raise ValueError('Unexpected overlapping single-user HARQ RBGs')
            action[0,r] = u
            reserved.add(r)
    blocked = {int(p.ue_index) for p in public.harq}
    candidates = [u for u in range(n)
                  if bool(eligible[u]) and u not in blocked]
    used = {u:0 for u in candidates}
    # Score every RBG independently; PF denominator derives only from ACKs
    # that have already appeared in the *public* observation.
    for r in range(18):
        if r in reserved:
            continue
        choices = [u for u in candidates if used[u] < max_rbgs_per_new_ue]
        if not choices:
            continue
        winner = max(choices, key=lambda u: (
            float(reported_scores[u,r]) / max(history.averages[u],history.floor), -u))
        if float(reported_scores[winner,r]) <= 0:
            continue
        action[0,r] = winner
        used[winner] += 1
    return action
