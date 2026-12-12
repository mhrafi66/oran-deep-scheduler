"""Plug in your own downlink scheduler.

A scheduler is any object with a method

    schedule(view: CellView) -> (shortlist, matrix)

which the simulator calls once per active cell and slot. ``view`` holds only what a real gNB knows at that
moment: its queues and packet deadlines, the latest CSI reports (already aged and possibly lost), HARQ state
and a proportional-fair history. It never holds the true channel.

The answer has two parts:

* ``shortlist``: up to ``SHORTLIST_SIZE`` local UE indices that may be scheduled this slot. Every UE with a
  HARQ retransmission must be on it (``view.retransmitting``).
* ``matrix``: an ``[8, 18]`` integer tensor, one row per user slot and one column per RBG, holding the
  local UE index scheduled there or -1. Several rows in one column means MU-MIMO co-scheduling on that RBG
  (at most ``view.max_layers`` rows used). The retransmissions in ``view.retry_matrix`` must be kept as they
  are; a UE may appear at most once per RBG.

The simulator checks the answer (``check_allocation``), then turns it into precoders and MCS from the same
reports, exactly as for the built-in schedulers. ``su_allocation`` builds a valid single-user answer from a
ranking of UEs, which is enough for many scheduler ideas: see ``examples/``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from oran_scheduler.schedulers.reported_pf import PublicACKPFHistory, reported_su_pf_allocation
from oran_scheduler.schedulers.shortlist import SHORTLIST_SIZE
from oran_scheduler.simulator.phase4_packet_world import PublicCellObservation, harq_new_data_blocked

NUM_RBGS = 18
USER_SLOTS = 8


@dataclass(frozen=True)
class CellView:
    """What one cell's scheduler may use in one slot (local UE indices throughout)."""
    cell: int                       # serving cell index, 0-20
    tti: int                        # slot index (0.5 ms slots)
    observation: PublicCellObservation  # queues, packets (arrival, deadline, bytes left), HARQ processes
    rates: torch.Tensor             # [UEs, 18] expected bits per resource element on each RBG (CQI after OLLA)
    csi_valid: torch.Tensor         # [UEs, 18] bool: a CSI report covers this UE and RBG
    rank: torch.Tensor              # [UEs] layers the gNB would send to each UE (1 or 2)
    can_take_new_data: torch.Tensor  # [UEs] bool: connected, has a free HARQ process, no retransmission due
    retransmitting: tuple[int, ...]  # UEs whose HARQ retransmission must be sent this slot
    retry_matrix: torch.Tensor      # [8, 18] the retransmissions on their reserved RBGs, -1 elsewhere
    retry_reservations: tuple       # the HARQ reservations behind retry_matrix (process, RBGs, layers)
    pf_ranking: tuple[int, ...]     # eligible UEs sorted by the proportional-fair metric, best first
    pf_history: PublicACKPFHistory  # ACK-based throughput averages used by PF (bytes per slot)
    data_re_per_rbg: torch.Tensor   # [18] data resource elements per RBG in one slot
    max_layers: int                 # most UEs that may share one RBG (MU-MIMO)

    @property
    def num_ues(self) -> int:
        return int(self.rates.shape[0])

    def head_of_line_delay(self, ue: int) -> int | None:
        """Slots the oldest unfinished packet of ``ue`` has waited, or None if its queue is empty."""
        arrivals = [p.arrival_tti for f in self.observation.flows if f.ue_index == ue for p in f.packets]
        return self.tti - min(arrivals) if arrivals else None

    def earliest_deadline(self, ue: int) -> int | None:
        """Last slot in which the most urgent unfinished packet of ``ue`` still counts as on time."""
        deadlines = [p.deadline_tti for f in self.observation.flows if f.ue_index == ue
                     for p in f.packets if p.deadline_tti is not None]
        return min(deadlines) if deadlines else None

    def queued_bytes(self, ue: int) -> int:
        """Bytes of ``ue`` that are neither delivered nor in flight (what a new transport block could carry)."""
        return sum(int(f.eligible_unsent_bytes) for f in self.observation.flows if f.ue_index == ue)


def build_cell_view(world, cell: int, state, rates: torch.Tensor, pf_ranking) -> CellView:
    """Collect the public inputs of ``cell`` from a ``TemporalWorld`` (called by the simulator)."""
    device = rates.device
    slots = world.slots
    public = state.packets
    retry_matrix = reported_su_pf_allocation(
        public=public, eligible=torch.zeros(slots, dtype=torch.bool, device=device), reported_scores=rates,
        history=world.pf[cell], retry_reservations=state.retry_reservations)
    blocked = torch.tensor([harq_new_data_blocked(public, u) for u in range(slots)], device=device)
    eligible = state.tensors.eligible[:slots].to(device) & ~blocked
    mapping = world.net.cells[cell].global_ue_by_local
    rank = torch.ones(slots, dtype=torch.long, device=device)
    every_rank = world.transmit_report().recommended_rank[0]
    for local, global_ue in mapping.items():
        rank[local] = int(every_rank[global_ue])
    return CellView(cell=cell, tti=state.tti_index, observation=public, rates=rates,
                    csi_valid=state.tensors.edge_valid[:slots].to(device), rank=rank, can_take_new_data=eligible,
                    retransmitting=tuple(int(r.ue_index) for r in state.retry_reservations),
                    retry_matrix=retry_matrix, retry_reservations=tuple(state.retry_reservations), pf_ranking=tuple(pf_ranking), pf_history=world.pf[cell],
                    data_re_per_rbg=world.data_re_per_rbg(), max_layers=world.mu_max_ues)


def check_allocation(view: CellView, shortlist: tuple[int, ...], matrix: torch.Tensor) -> None:
    """Raise ``ValueError`` if a scheduler's answer breaks a rule a real gNB could not break."""
    if len(shortlist) > SHORTLIST_SIZE or len(set(shortlist)) != len(shortlist):
        raise ValueError(f'the shortlist must hold at most {SHORTLIST_SIZE} distinct UEs')
    if any(not 0 <= u < view.num_ues for u in shortlist):
        raise ValueError('the shortlist holds an unknown UE index')
    missing = set(view.retransmitting) - set(shortlist)
    if missing:
        raise ValueError(f'UEs {sorted(missing)} have a HARQ retransmission due and must be on the shortlist')
    if tuple(matrix.shape) != (USER_SLOTS, NUM_RBGS):
        raise ValueError(f'the allocation must be a [{USER_SLOTS}, {NUM_RBGS}] tensor')
    kept = view.retry_matrix >= 0
    if not torch.equal(matrix[kept], view.retry_matrix[kept]):
        raise ValueError('a HARQ retransmission was moved or dropped; keep view.retry_matrix as it is')
    allowed = set(shortlist)
    retrying = set(view.retransmitting)
    for rbg in range(NUM_RBGS):
        column = [int(u) for u in matrix[:, rbg].tolist() if u >= 0]
        if len(column) != len(set(column)):
            raise ValueError(f'a UE appears twice on RBG {rbg}')
        if len(column) > view.max_layers:
            raise ValueError(f'RBG {rbg} carries {len(column)} UEs; at most {view.max_layers} may share an RBG')
        for u in column:
            if u not in allowed:
                raise ValueError(f'UE {u} is scheduled on RBG {rbg} but is not on the shortlist')
            new_data = not bool(view.retry_matrix[:, rbg].eq(u).any())
            if new_data and (u in retrying or not bool(view.can_take_new_data[u])):
                raise ValueError(f'UE {u} cannot take new data this slot (HARQ busy or not eligible)')


def su_allocation(view: CellView, ranking, *, buffer_aware: bool = True):
    """A valid single-user answer from a ranking: (shortlist, matrix).

    The shortlist is the retransmitting UEs, then ``ranking`` in order. RBGs go to the shortlisted UEs
    the way the built-in PF does it (best reported rate relative to the PF average), and with
    ``buffer_aware`` a UE stops taking RBGs once its queue fits.
    """
    shortlist = _shortlist(view, ranking)
    allowed = torch.zeros(view.num_ues, dtype=torch.bool, device=view.rates.device)
    if shortlist:
        allowed[list(shortlist)] = True
    matrix = reported_su_pf_allocation(
        public=view.observation, eligible=allowed & view.can_take_new_data, reported_scores=view.rates,
        history=view.pf_history, retry_reservations=view.retry_reservations,
        **({'data_re_per_rbg': view.data_re_per_rbg} if buffer_aware else {}))
    return shortlist, matrix


def _shortlist(view: CellView, ranking) -> tuple[int, ...]:
    """Retransmitting UEs first, then ``ranking`` (eligible UEs only), cut to ``SHORTLIST_SIZE``."""
    retry = list(view.retransmitting)
    rest = [int(u) for u in ranking if int(u) not in retry and bool(view.can_take_new_data[int(u)])]
    return tuple((retry + list(dict.fromkeys(rest)))[:SHORTLIST_SIZE])


__all__ = ['CellView', 'SHORTLIST_SIZE', 'build_cell_view', 'check_allocation', 'su_allocation']
