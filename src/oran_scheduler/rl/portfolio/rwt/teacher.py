"""Causal SU-PF and existing PF-Greedy SDS, executed by the native bridge.

MU score uses the common REPORT-ONLY RZF/MRC predictor, not live H or ACKs.
These are heuristic labels. Actual delayed packet returns remain separate.
"""
import torch
from dataclasses import replace
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.phase6_r_reported_pf import reported_su_pf_allocation
from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.schedulers.pf_greedy_sds import run_pf_greedy_sds, PFGreedySDSConfig, PFGreedyRBGScore
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
from ..w_actor import group_catalogue


def su_new_data_allocation(*,public,eligible,rates,history,reservations):
    """Only seed free bands; the native bridge owns possibly overlapping MU retries."""
    scores=rates.clone()
    for reservation in reservations:scores[:,list(reservation.rbgs)]=0.
    return reported_su_pf_allocation(public=public,eligible=eligible,reported_scores=scores,
        history=history,retry_reservations=())


def allocation_labels(matrix, architecture):
    """Candidate positions [-1,9] -> canonical native action; no identity sorting bug."""
    if matrix.shape != (8,18) or matrix.dtype != torch.long or bool(((matrix < -1)|(matrix > 9)).any()):
        raise ValueError('Expected 8x18 candidate-position allocation')
    actions = torch.zeros_like(matrix)
    incidence = torch.zeros(18,10,dtype=torch.bool,device=matrix.device)
    for m in range(18):
        members = sorted(u for u in matrix[:,m].tolist() if u >= 0)
        if len(members) != len(set(members)):
            raise ValueError('Duplicate UE in teacher group')
        if members:
            actions[:len(members),m] = torch.tensor(members,device=matrix.device)+1
            incidence[m,members] = True
    if architecture in ('R','T'):
        return actions
    if architecture == 'W':
        catalogue = group_catalogue().to(matrix.device)
        match = (catalogue[None] == incidence[:,None]).all(-1)
        if not bool((match.sum(-1)==1).all()):
            raise ValueError('Teacher group absent from exact W catalogue')
        return match.long().argmax(-1)
    raise ValueError('Only R/W/T teacher conversions are supported')


@torch.no_grad()
def teacher_actions(world, architecture, *, mu=True, shortlist_only=False):
    if shortlist_only and architecture!='T':raise ValueError('PF shortlist control is T-only')
    result, stats = {}, dict(reported_group_evaluations=0)
    for c in range(world.p.active_cells):
        state, rates, ranking = world.policy_inputs(c)
        ids = tuple(shortlist_with_required_retries(state, ranking))
        # T's conditional Bernoulli gather is sorted by stable local identity.
        if architecture == 'T': ids = tuple(sorted(ids))
        if shortlist_only:
            optional=torch.zeros(40,dtype=torch.bool,device=world.device)
            if ids:optional[list(ids)]=True
            for reservation in state.retry_reservations:optional[reservation.ue_index]=False
            result[c]=dict(subset=optional,allocation_actions=None)
            continue
        obs = from_phase4(state.tensors, ids).to(world.device)
        allowed = torch.zeros(world.p.users,dtype=torch.bool,device=world.device)
        if ids: allowed[list(ids)] = True
        physical = su_new_data_allocation(public=state.packets,
            eligible=allowed & state.tensors.eligible[:world.p.users].to(world.device),
            rates=rates, history=world.pf[c], reservations=state.retry_reservations)
        matrix = torch.full_like(physical,-1)
        for pos,u in enumerate(ids): matrix[physical==u] = pos
        # Native new-data trace excludes immutable HARQ reservations. The
        # existing bridge restores them, with their original MCS/rank/bands.
        for reservation in state.retry_reservations: matrix[:,list(reservation.rbgs)] = -1
        if mu and bool((matrix >= 0).any()):
            mapping = world.net.cells[c].global_ue_by_local
            candidates = torch.tensor([mapping[u] for u in ids],device=world.device,dtype=torch.long)
            def score(selected, band):
                if not bool(obs.rbg[band,2] > .5) or not bool(obs.eligible[selected].all()):
                    return PFGreedyRBGScore(rates.new_zeros(()),rates.new_zeros(len(selected)))
                if int(obs.ranks[selected].sum()) > 16:
                    return PFGreedyRBGScore(rates.new_zeros(()),rates.new_zeros(len(selected)))
                one = torch.full_like(matrix,-1); one[:len(selected),band] = selected
                missing = frozenset((mapping[ids[int(u)]],band) for u in selected
                                   if not bool(obs.edge_valid[int(u),band]))
                rank=world.radio.report.recommended_rank.clone()
                for u in selected:rank[0,mapping[ids[int(u)]]]=obs.ranks[int(u)]
                plan = freeze_transmitter_from_report(allocation=CellAllocation(one),candidate_ues=candidates,
                    reported_csi=replace(world.radio.report,recommended_rank=rank),report_tti=state.tensors.report_tti,
                    decision_tti=state.tti_index,subcarriers_per_rbg=world.radio.geometry.nominal_sc_per_rbg,
                    rbg_subcarrier_spans=world.radio.geometry.sc_spans,serving_cell_index=c,
                    tx_power_w=world.radio.power,noise_power_w=world.radio.noise,missing_edges=missing,
                    **({} if world.radio.interference is None
                       else {'reported_interference_w': world.radio.interference}))
                b = plan.bands[0]
                per_layer = torch.log2(1+b.predicted_sinr).mean(0).sum(0)*30000.
                per_ue = torch.stack([per_layer[b.layer_ue_position==j].sum() for j in range(len(selected))])
                return PFGreedyRBGScore(per_ue.sum(),per_ue)
            averages = rates.new_tensor([max(world.pf[c].floor,world.pf[c].averages[u]) for u in ids])
            grown = run_pf_greedy_sds(CellAllocation(matrix),len(ids),averages,score,PFGreedySDSConfig(),
                                      candidate_valid_mask=obs.eligible[:len(ids)])
            matrix = grown.allocation.candidate_by_user_slot
            stats['reported_group_evaluations'] += grown.num_phy_evaluations
        labels = allocation_labels(matrix,architecture)
        if architecture == 'T':
            optional = torch.zeros(40,dtype=torch.bool,device=world.device)
            if ids: optional[list(ids)] = True
            for reservation in state.retry_reservations: optional[reservation.ue_index] = False
            labels = dict(subset=optional,allocation_actions=labels)
        result[c] = labels
    return result, stats
