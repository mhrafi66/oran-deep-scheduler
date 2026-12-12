"""A3 handover for the Phase IV temporal world (``RadioFidelity.handover``).

What happens, in 3GPP terms (TS 38.331 event A3, TS 38.133 interruption):

1. Measurement. At each CSI occasion a UE measures the RSRP of every cell
   (``TemporalRadio._measure_rsrp``) and smooths it with the layer-3 filter
   F = (1 - a) F + a M, a = 1/2^(k/4).
2. Event A3. A neighbour cell whose filtered RSRP exceeds the serving cell's
   by more than the hysteresis starts the time-to-trigger (TTT) timer. If the
   condition holds (for the same neighbour) for the whole TTT, the handover is
   triggered (``A3Trigger``).
3. Execution (``TemporalWorld``). The source cell forwards the UE's unfinished
   packets (original size, arrival and deadline kept) and abandons its HARQ
   processes; the UE gets no service for the interruption time (RACH and RRC
   reconfiguration, tens of ms in TS 38.133); then the target cell admits it
   into a free UE slot of the same traffic kind. The UE must send a CSI report
   to the target before it gets a measured rate, its OLLA offset restarts from
   the target cell's prior and its PF average restarts.

Simplifications (documented): RSRP comes from the CSI-RS measurement that the
interference measurement already makes, so a lost CSI report also skips that
RSRP sample; there is no radio-link failure or handover failure model; a
handover is postponed (and counted) when the target has no free slot of the
UE's kind (an admission-control stand-in).
"""
from __future__ import annotations

import torch

TTI_MS = 0.5


class A3Trigger:
    """Event A3 with hysteresis and time to trigger, for all UEs at once.

    ``step(t, rsrp_db, serving, eligible)`` returns the UEs whose A3 condition
    has held for the TTT, with their target cells. ``rsrp_db`` is [UE, cell]
    (NaN = not yet measured); only cells ``< active_cells`` can be targets.
    """

    def __init__(self, ues: int, active_cells: int, hysteresis_db: float, ttt_ms: float):
        self.active_cells = active_cells
        self.hysteresis_db = hysteresis_db
        self.ttt_ttis = round(ttt_ms / TTI_MS)
        self.candidate = torch.full((ues,), -1, dtype=torch.long)
        self.since = torch.zeros(ues, dtype=torch.long)

    def step(self, t: int, rsrp_db: torch.Tensor, serving: torch.Tensor,
             eligible: torch.Tensor) -> list[tuple[int, int]]:
        rsrp = rsrp_db[:, :self.active_cells].detach().cpu().double()
        own = rsrp.gather(1, serving[:, None]).squeeze(1)
        others = rsrp.clone()
        others[torch.arange(len(serving)), serving] = float('-inf')
        others = torch.nan_to_num(others, nan=float('-inf'))
        best_db, best = others.max(dim=1)
        entering = eligible & ~torch.isnan(own) & (best_db > own + self.hysteresis_db)
        restart = entering & (best != self.candidate)
        self.since = torch.where(restart, torch.full_like(self.since, t), self.since)
        self.candidate = torch.where(entering, best, torch.full_like(self.candidate, -1))
        fire = entering & (t - self.since >= self.ttt_ttis)
        return [(int(u), int(best[u])) for u in torch.nonzero(fire).flatten().tolist()]

    def reset_ue(self, ue: int) -> None:
        self.candidate[ue] = -1


__all__ = ['A3Trigger', 'TTI_MS']
