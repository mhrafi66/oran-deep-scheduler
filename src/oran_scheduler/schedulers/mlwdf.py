"""M-LWDF weights: the classical deadline-aware comparator of the deadline evaluation.

M-LWDF (Modified Largest Weighted Delay First; Andrews et al., "Providing quality of service over a
shared wireless link", IEEE Commun. Mag. 2001) serves the UE with the largest

    a_i * W_i * r_i / R_i,      a_i = -ln(delta_i) / T_i,

where:

- W_i is the head-of-line delay;
- T_i is the delay budget;
- delta_i is the allowed share of late packets;
- r_i / R_i is the proportional-fair ratio.

Flows without a real deadline keep the plain PF ratio. This is the LTE-Sim convention (Piro et al.,
IEEE Trans. Veh. Technol. 2011).

The scheduler reuses the MU Baseline pipeline (shortlist, buffer-aware SU-PF, then the first-improvement
spatial step). Each UE's PF average is replaced by average / weight, so every place that ranks by
r / R ranks by the M-LWDF metric instead. The PF history itself is not touched.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log

TTI_S = 0.5e-3
BEST_EFFORT_PDB_TTIS = 512
# Allowed late share per flow type, from the spec: XR 99% success (TR 38.838), 5QI 82 PER 1e-4, VoIP 98%.
ALLOWED_LATE = {'xr_cg': 1e-2, 'dc_5qi82': 1e-4, 'voip': 2e-2, 'delay_critical': 1e-2, 'interactive': 1e-2}
DEFAULT_ALLOWED_LATE = 1e-2


@dataclass
class WeightedHistory:
    """Stand-in for ``PublicACKPFHistory`` with averages already divided by the M-LWDF weight."""
    num_ues: int
    averages: list
    floor: float = 1e-12


def head_of_line_ttis(public, tti: int, num_ues: int) -> list:
    """TTIs the oldest packet with unsent bytes has waited, counting its arrival slot (0 if none)."""
    hol = [0] * num_ues
    for flow in public.flows:
        u = flow.ue_index
        if not 0 <= u < num_ues:
            continue
        for p in flow.packets:
            if p.eligible_unsent_bytes > 0 and not p.failed_original:
                hol[u] = max(hol[u], tti - p.arrival_tti + 1)
    return hol


def mlwdf_weights(public, tti: int, flow_type_of, num_ues: int) -> list:
    """Per-UE weight: a_i * W_i (seconds) for deadline flows, 1 for best effort.

    ``flow_type_of(u)`` gives the protocol FlowType of local UE slot u (name, pdb_ttis).
    """
    hol = head_of_line_ttis(public, tti, num_ues)
    w = []
    for u in range(num_ues):
        kind = flow_type_of(u)
        if kind is None or kind.pdb_ttis >= BEST_EFFORT_PDB_TTIS:
            w.append(1.0)
            continue
        a = -log(ALLOWED_LATE.get(kind.name, DEFAULT_ALLOWED_LATE)) / (kind.pdb_ttis * TTI_S)
        w.append(a * hol[u] * TTI_S)
    return w


def weighted_history(history, weights) -> WeightedHistory:
    """averages / weight (a zero weight, i.e. an empty queue, gives an infinite average: never chosen)."""
    avg = [max(a, history.floor) / w if w > 0 else float('inf') for a, w in zip(history.averages, weights)]
    return WeightedHistory(num_ues=history.num_ues, averages=avg)
