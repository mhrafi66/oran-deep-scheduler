"""Pass 1: exact host-snapshot transcription of oran_scheduler.simulator.phase6_r_phy_bridge.bridge_r_action.

Same checks, same order, same error messages, same returned objects. The ONLY change: the small device tensors the
validity checks read element-by-element (actor actions/trace actions/decision allocation, observation.rbg[:,2],
eligible, ue_valid, edge_valid) are copied to the host in ONE batched transfer, and the identical integer/boolean logic
runs on those host copies. The merged allocation is built on the host and moved to the actor's device once, so the
returned DownlinkSchedulingDecision carries an equal-valued device tensor of the same dtype/shape as the native one.
Everything after the validated decision (rank override + freeze) is kept on the native device path.
"""
from dataclasses import is_dataclass, replace
import torch
from oran_scheduler.simulator import phase6_r_phy_bridge as PB
from oran_scheduler.schedulers.allocation import CellAllocation, validate_cell_allocation

STAGES, M, K = PB.STAGES, PB.M, PB.K
STATS = dict(calls=0)


def bridge_r_action_fast(*, state, observation, trace, reported_csi, local_to_global, serving_cell_index, tx_power_w,
                         noise_power_w, subcarriers_per_rbg, reported_interference_w=0., batch_index=0, rbg_subcarrier_spans=None):
    STATS['calls'] += 1
    if not isinstance(state, PB.Phase4WorldState):
        raise TypeError('Expected public Phase4WorldState')
    state.require_training_ready()
    observation.validate()
    if not isinstance(trace, PB.RTrace):
        raise TypeError('Expected an RTrace from the actor')
    if (state.tti_index != observation.tti_index or
            state.tensors.report_tti != observation.report_tti or
            state.tensors.radio_source_id != observation.radio_source_id):
        raise ValueError('Causal observation does not belong to this public state')
    if type(serving_cell_index) is not int or serving_cell_index < 0:
        raise ValueError('Invalid physical cell index')

    actions = trace.allocation.candidate_by_user_slot
    dev = observation.ue.device
    # ---- the one batched device->host snapshot of everything the checks read element-wise
    if actions.shape != (STAGES, M) or actions.dtype not in (torch.int32, torch.int64) or actions.device != dev:
        raise ValueError('Inconsistent actor trace / allocation')
    nk = observation.eligible.shape[0]
    parts = [actions.reshape(-1).to(torch.float64), trace.actions.reshape(-1).to(torch.float64),
             trace.decision.allocation.candidate_by_user_slot.reshape(-1).to(torch.float64),
             observation.rbg[:, 2].to(torch.float64), observation.eligible.to(torch.float64),
             observation.ue_valid.to(torch.float64), observation.edge_valid.reshape(-1).to(torch.float64)]
    sizes = [p.numel() for p in parts]
    host = torch.cat(parts).cpu()
    h_act, h_tact, h_dec, h_rbg2, h_elig, h_uev, h_edge = torch.split(host, sizes)
    a_cpu = h_act.to(actions.dtype).reshape(STAGES, M)
    ta_cpu = h_tact.to(trace.actions.dtype).reshape(trace.actions.shape)
    dec_cpu = h_dec.to(trace.decision.allocation.candidate_by_user_slot.dtype).reshape(STAGES, M)
    edge_cpu = h_edge.to(torch.bool).reshape(observation.edge_valid.shape)

    ids = tuple(u for u in observation.candidate_ids if u >= 0)
    if ids:
        public_mask = state.tensors.edge_valid[list(ids)].to('cpu')
        if not torch.equal(public_mask, edge_cpu[:len(ids)]):
            raise ValueError('Shortlist report validity differs from published cell state')
    if trace.decision.queue_ue_by_candidate != ids:
        raise ValueError('Actor decision shortlist differs from its observation')
    if (not torch.equal(a_cpu, ta_cpu.to(a_cpu.dtype) - 1) or not torch.equal(a_cpu, dec_cpu)):
        raise ValueError('Inconsistent actor trace / allocation')
    validate_cell_allocation(CellAllocation(a_cpu), num_candidates=K)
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
    occupied = {}
    for ue, reservation in retry.items():
        if (not reservation.rbgs or len(set(reservation.rbgs)) != len(reservation.rbgs)
                or any(type(r) is not int or not 0 <= r < M for r in reservation.rbgs)):
            raise ValueError('Invalid mandatory HARQ RBG reservation')
        for r in reservation.rbgs:
            occupied.setdefault(r, []).append(ids.index(ue))
    if any(len(users) > STAGES for users in occupied.values()):
        raise ValueError('More than eight retransmissions on one RBG')

    merged = a_cpu.clone()
    rbg2 = h_rbg2.tolist(); elig = h_elig.tolist(); uev = h_uev.tolist()
    for rbg, users in occupied.items():
        if bool((merged[:, rbg] != -1).any()):
            raise ValueError('Actor scheduled new data on mandatory HARQ RBG')
        if float(rbg2[rbg]) > .5:
            raise ValueError('HARQ reserved RBG was not masked from actor')
        for j, candidate_pos in enumerate(users):
            merged[j, rbg] = candidate_pos
    for rbg in range(M):
        if rbg not in occupied and bool((merged[:, rbg] != -1).any()):
            if float(rbg2[rbg]) <= .5:
                raise ValueError('Actor selected a physically unavailable RBG')
            for pos in merged[:, rbg].tolist():
                if pos >= 0 and (not bool(elig[pos]) or not bool(uev[pos])):
                    raise ValueError('Actor selected an ineligible new-data UE')
    validate_cell_allocation(CellAllocation(merged), num_candidates=K)

    busy = bool((merged >= 0).any())
    merged_dev = merged.to(dev)                                  # the one host->device copy of the validated allocation
    decision = PB.DownlinkSchedulingDecision(CellAllocation(merged_dev), ids, None)
    if not busy:
        return PB.RBridgedAction(decision, PB.SilentCell(serving_cell_index, state.tti_index), ())
    merged = merged_dev
    # ---------------- unchanged native continuation (grant construction; outside the B timer) ----------------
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
    report_for_plan = replace(reported_csi, recommended_rank=forced_rank)
    plan = PB.freeze_transmitter_from_report(
        allocation=decision.allocation, candidate_ues=torch.tensor(mapped, dtype=torch.long, device=rank.device),
        reported_csi=report_for_plan, report_tti=observation.report_tti, decision_tti=state.tti_index,
        subcarriers_per_rbg=subcarriers_per_rbg, serving_cell_index=serving_cell_index, tx_power_w=tx_power_w,
        noise_power_w=noise_power_w, reported_interference_w=reported_interference_w, batch_index=batch_index,
        missing_edges=frozenset(missing), rbg_subcarrier_spans=rbg_subcarrier_spans)
    for ue, reservation in retry.items():
        bands = tuple(b.rbg_index for b in plan.bands if local_to_global[ue] in b.physical_ues)
        if bands != tuple(sorted(reservation.rbgs)):
            raise ValueError('Frozen retransmission does not preserve its exact RBG set')
    return PB.RBridgedAction(decision, plan, tuple(sorted(retry)))


def install():
    from oran_scheduler.rl.portfolio import physical_bridge as PBR
    PB.bridge_r_action = bridge_r_action_fast
    PBR.bridge_r_action = bridge_r_action_fast
