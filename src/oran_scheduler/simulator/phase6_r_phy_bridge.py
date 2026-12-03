"""Architecture R: fail-closed action/identity/HARQ bridge to the frozen PHY.

This module never sees hidden/current channel H and never advances radio time.
The joint simulator remains responsible for coupled decoding, MCS/BLER,
packet state, delayed ACKs, and per-UE service accounting.
"""
from __future__ import annotations

from dataclasses import dataclass, replace, is_dataclass
from typing import Mapping, Sequence

import torch

from oran_scheduler.rl.phase6_r_actor import RObservation, RTrace, K, M, STAGES
from oran_scheduler.schedulers.allocation import CellAllocation, validate_cell_allocation
from oran_scheduler.simulator.phase4_causal_phy import (
    FrozenTransmitPlan, freeze_transmitter_from_report,
)
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
from oran_scheduler.simulator.phase4_training_world import Phase4WorldState
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision


@dataclass(frozen=True)
class RBridgedAction:
    decision: DownlinkSchedulingDecision
    transmission: FrozenTransmitPlan | SilentCell
    retried_local_ues: tuple[int, ...]


def shortlist_with_required_retries(
    state: Phase4WorldState, ranked_local_ues: Sequence[int],
) -> tuple[int, ...]:
    """Reserve shortlist slots for mandatory HARQ, then fill with PF ranking.

    This helper DOES NOT require a waiting-retry UE to be `eligible` for new TBs.
    """
    if not isinstance(state, Phase4WorldState):
        raise TypeError('Expected a public Phase4WorldState')
    admitted = state.tensors.ue_valid
    retry = tuple(int(x.ue_index) for x in state.retry_reservations)
    proposed = tuple(ranked_local_ues)
    if len(retry) != len(set(retry)) or len(retry) > K:
        raise ValueError('HARQ retry list cannot fit in 10 candidate slots')
    if any(type(u) is not int or not 0 <= u < 40 or not bool(admitted[u])
           for u in (*retry, *proposed)):
        raise ValueError('Shortlist includes nonadmitted or invalid local UE')
    if len(proposed) != len(set(proposed)):
        raise ValueError('Repeated PF candidate')
    return tuple((list(retry) + [u for u in proposed if u not in retry])[:K])


def bridge_r_action(
    *, state: Phase4WorldState, observation: RObservation, trace: RTrace,
    reported_csi: object, local_to_global: Mapping[int, int],
    serving_cell_index: int, tx_power_w: float, noise_power_w: float,
    subcarriers_per_rbg: int, reported_interference_w: float = 0.,
    batch_index: int = 0,
    rbg_subcarrier_spans: tuple[tuple[int, int], ...] | None = None,
) -> RBridgedAction:
    """Merge mandatory retries with R's *new-data* action, then freeze from CSI.

    `trace` is the actor's unmodified PPO action. Reserved HARQ RBGs are not
    actor actions, so mandatory retry additions must NOT enter its log-prob.
    """
    if not isinstance(state, Phase4WorldState):
        raise TypeError('Expected public Phase4WorldState')
    state.require_training_ready()
    observation.validate()
    if not isinstance(trace, RTrace):
        raise TypeError('Expected an RTrace from the actor')
    if (state.tti_index != observation.tti_index or
            state.tensors.report_tti != observation.report_tti or
            state.tensors.radio_source_id != observation.radio_source_id):
        raise ValueError('Causal observation does not belong to this public state')
    if type(serving_cell_index) is not int or serving_cell_index < 0:
        raise ValueError('Invalid physical cell index')

    ids = tuple(u for u in observation.candidate_ids if u >= 0)
    if ids:
        public_mask=state.tensors.edge_valid[list(ids)].to(observation.edge_valid.device)
        if not torch.equal(public_mask,observation.edge_valid[:len(ids)]):
            raise ValueError('Shortlist report validity differs from published cell state')
    if trace.decision.queue_ue_by_candidate != ids:
        raise ValueError('Actor decision shortlist differs from its observation')
    actions = trace.allocation.candidate_by_user_slot
    if (actions.shape != (STAGES, M) or actions.dtype not in (torch.int32, torch.int64)
            or actions.device != observation.ue.device
            or not torch.equal(actions, trace.actions.to(actions.dtype) - 1)
            or not torch.equal(actions, trace.decision.allocation.candidate_by_user_slot)):
        raise ValueError('Inconsistent actor trace / allocation')
    validate_cell_allocation(trace.allocation, num_candidates=K)
    if any(type(g) is not int or g < 0 for g in local_to_global.values()):
        raise ValueError('Invalid physical UE map')
    if any(u not in local_to_global for u in ids):
        raise ValueError('Candidate has no stable global UE mapping')
    mapped = tuple(local_to_global[u] for u in ids)
    if len(set(mapped)) != len(mapped):
        raise ValueError('Duplicate physical UE mapping')

    retry = {int(x.ue_index): x for x in state.retry_reservations}
    if len(retry) != len(state.retry_reservations) or not set(retry).issubset(ids):
        raise ValueError('Mandatory HARQ UE is missing from actor shortlist')
    if any(type(r.num_layers) is not int or r.num_layers not in (1, 2) for r in retry.values()):
        raise ValueError('Unsupported HARQ layer count')
    occupied: dict[int, list[int]] = {}
    for ue, reservation in retry.items():
        if (not reservation.rbgs or len(set(reservation.rbgs)) != len(reservation.rbgs)
                or any(type(r) is not int or not 0 <= r < M for r in reservation.rbgs)):
            raise ValueError('Invalid mandatory HARQ RBG reservation')
        for r in reservation.rbgs:
            occupied.setdefault(r, []).append(ids.index(ue))
    if any(len(users) > STAGES for users in occupied.values()):
        raise ValueError('More than eight retransmissions on one RBG')

    merged = actions.clone()
    for rbg, users in occupied.items():
        if bool((merged[:, rbg] != -1).any()):
            raise ValueError('Actor scheduled new data on mandatory HARQ RBG')
        if float(observation.rbg[rbg, 2]) > .5:
            raise ValueError('HARQ reserved RBG was not masked from actor')
        for j, candidate_pos in enumerate(users):
            merged[j, rbg] = candidate_pos
    for rbg in range(M):
        if rbg not in occupied and bool((merged[:, rbg] != -1).any()):
            if float(observation.rbg[rbg, 2]) <= .5:
                raise ValueError('Actor selected a physically unavailable RBG')
            for pos in merged[:, rbg].tolist():
                if pos >= 0 and (not bool(observation.eligible[pos]) or
                                 not bool(observation.ue_valid[pos])):
                    raise ValueError('Actor selected an ineligible new-data UE')
    validate_cell_allocation(CellAllocation(merged), num_candidates=K)

    decision = DownlinkSchedulingDecision(CellAllocation(merged), ids, None)
    if not bool((merged >= 0).any()):
        return RBridgedAction(decision, SilentCell(serving_cell_index, state.tti_index), ())

    if not is_dataclass(reported_csi):
        raise TypeError('Published CSI must be an immutable-by-convention dataclass snapshot')
    rank = getattr(reported_csi, 'recommended_rank', None)
    if not isinstance(rank, torch.Tensor) or rank.ndim != 2 or not 0 <= batch_index < rank.shape[0]:
        raise ValueError('Invalid published CSI ranks')
    if rank.device != observation.ue.device or max(mapped) >= rank.shape[1]:
        raise ValueError('Published CSI device/UE identity mismatch')
    forced_rank = rank.clone()
    for ue, reservation in retry.items():
        forced_rank[batch_index, local_to_global[ue]] = reservation.num_layers
    missing = set()
    for pos, ue in enumerate(ids):
        scheduled = (merged == pos).any(dim=0)
        for r in torch.where(scheduled & ~observation.edge_valid[pos])[0].tolist():
            missing.add((mapped[pos], r))
        if not scheduled.any() or ue in retry:
            continue
        if any(g == mapped[pos] for g, _ in missing):
            forced_rank[batch_index, mapped[pos]] = 1
        elif int(rank[batch_index, mapped[pos]]) != int(observation.ranks[pos]):
            raise ValueError('Actor reported rank disagrees with transmit CSI')
    # Only public original-HARQ rank constraints may override *reported* RI.
    # Never mutate the published report or derive a rank from hidden H.
    report_for_plan = replace(reported_csi, recommended_rank=forced_rank)
    plan = freeze_transmitter_from_report(
        allocation=decision.allocation,
        candidate_ues=torch.tensor(mapped, dtype=torch.long, device=rank.device),
        reported_csi=report_for_plan,
        report_tti=observation.report_tti,
        decision_tti=state.tti_index,
        subcarriers_per_rbg=subcarriers_per_rbg,
        serving_cell_index=serving_cell_index,
        tx_power_w=tx_power_w, noise_power_w=noise_power_w,
        reported_interference_w=reported_interference_w,
        batch_index=batch_index, missing_edges=frozenset(missing),
        rbg_subcarrier_spans=rbg_subcarrier_spans,
    )
    for ue, reservation in retry.items():
        bands = tuple(b.rbg_index for b in plan.bands if local_to_global[ue] in b.physical_ues)
        if bands != tuple(sorted(reservation.rbgs)):
            raise ValueError('Frozen retransmission does not preserve its exact RBG set')
    return RBridgedAction(decision, plan, tuple(sorted(retry)))
