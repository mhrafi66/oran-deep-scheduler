"""CPU action/identity/HARQ contract tests. No actual Sionna decode here."""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.simulator.phase4_training_world import (
    Phase4WorldState, PublicHARQReservation,
)
from oran_scheduler.simulator.phase6_r_phy_bridge import (
    bridge_r_action, shortlist_with_required_retries,
)
from oran_scheduler.simulator import phase6_r_phy_bridge as bridge
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors


def fullpool(*, available=18, valid=(0, 2, 5), eligible=(0, 2, 5)):
    ue = torch.zeros(40, 16)
    packet = torch.zeros(40, 4, 14)
    packet_valid = torch.zeros(40, 4, dtype=torch.bool)
    history = torch.zeros(40, 8, 6)
    history_valid = torch.zeros(40, 8, dtype=torch.bool)
    edge = torch.zeros(40, 18, 8)
    edge_valid = torch.zeros(40, 18, dtype=torch.bool)
    pair = torch.zeros(18, 40, 40, 4)
    rbg = torch.zeros(18, 6)
    rbg[:available, 2] = 1.
    ue_valid = torch.zeros(40, dtype=torch.bool)
    is_eligible = torch.zeros(40, dtype=torch.bool)
    for i, u in enumerate(valid):
        ue_valid[u] = True
        is_eligible[u] = u in eligible
        ue[u, 10] = 0.5 if u != 2 else 1.
        packet_valid[u, 0] = True
        edge_valid[u, :available] = True
    return Phase4CausalTensors(
        tti_index=2, ue=ue, packet=packet, packet_valid=packet_valid,
        history=history, history_valid=history_valid, edge=edge,
        edge_valid=edge_valid, pair=pair, rbg=rbg,
        global_features=torch.zeros(12), prefix=torch.zeros(18, 10, 5),
        ue_valid=ue_valid, eligible=is_eligible,
        radio_complete=True, report_tti=1,
        radio_source_id='published:bridge-unit-test',
    )


def setup(retry=(), *, available=18, eligible=(0, 2, 5)):
    full = fullpool(available=available, eligible=eligible)
    for reservation in retry:
        full.rbg[list(reservation.rbgs), 2] = 0
    state = Phase4WorldState(2, None, full, retry, 0)
    ids = shortlist_with_required_retries(state, (0, 2, 5))
    obs = from_phase4(full, ids)
    return state, obs


def run_trace(obs, *, decisions=()):
    actions = torch.zeros(8, 18, dtype=torch.long)
    for stage, rbg, candidate in decisions:
        actions[stage, rbg] = candidate
    return RRelationalActor().rollout(obs, actions=actions)


def invoke(monkeypatch, state, obs, trace, *, serving_cell=6, mapping=None, rank=None):
    mapping = {0: 6, 2: 8, 5: 9} if mapping is None else mapping
    if rank is None:
        rank = torch.ones(1, 12, dtype=torch.long)
        rank[0, 8] = 2
    from dataclasses import dataclass
    @dataclass
    class MockReport:
        recommended_rank: torch.Tensor
    report = MockReport(rank)
    events = []
    def freeze(**kwargs):
        events.append(kwargs)
        allocation = kwargs['allocation'].candidate_by_user_slot
        @dataclass
        class MockBand:
            rbg_index: int
            physical_ues: tuple[int, ...]
        bands = []
        for r in range(18):
            users = [kwargs['candidate_ues'][int(x)].item() for x in allocation[:, r] if x >= 0]
            if users:
                bands.append(MockBand(r, tuple(users)))
        @dataclass
        class MockPlan:
            bands: tuple
        return MockPlan(tuple(bands))
    monkeypatch.setattr(bridge, 'freeze_transmitter_from_report', freeze)
    result = bridge_r_action(
        state=state, observation=obs, trace=trace, reported_csi=report,
        local_to_global=mapping, serving_cell_index=serving_cell,
        tx_power_w=1., noise_power_w=.1, subcarriers_per_rbg=12,
    )
    return result, events


def test_no_new_data_returns_explicit_silence_without_freeze(monkeypatch):
    state, obs = setup(available=0)
    trace = run_trace(obs)
    result, events = invoke(monkeypatch, state, obs, trace)
    assert isinstance(result.transmission, SilentCell)
    assert result.transmission.decision_tti == 2
    assert not events


def test_actor_new_data_maps_local_ids_to_global_phy_without_change_to_trace(monkeypatch):
    state, obs = setup()
    trace = run_trace(obs, decisions=((0, 0, 1), (0, 1, 2)))
    before = trace.allocation.candidate_by_user_slot.clone()
    result, events = invoke(monkeypatch, state, obs, trace)
    assert len(events) == 1
    assert events[0]['candidate_ues'].tolist() == [6, 8, 9]
    assert events[0]['report_tti'] == 1 and events[0]['decision_tti'] == 2
    assert result.decision.queue_ue_by_candidate == (0, 2, 5)
    assert tuple(result.transmission.bands[0].physical_ues) == (6,)
    assert torch.equal(trace.allocation.candidate_by_user_slot, before)


def test_harq_forced_rbg_and_rank_without_affecting_actor_trace(monkeypatch):
    retry = (PublicHARQReservation(2, (1, 3), 4, 1, 80),)
    state, obs = setup(retry=retry, eligible=(0, 5))
    assert obs.candidate_ids[0] == 2
    trace = run_trace(obs, decisions=((0, 0, 2),))
    result, events = invoke(monkeypatch, state, obs, trace,
                            rank=torch.tensor([[1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1]]))
    assert result.retried_local_ues == (2,)
    assert [b.rbg_index for b in result.transmission.bands] == [0, 1, 3]
    assert events[0]['reported_csi'].recommended_rank[0, 8].item() == 1
    assert result.decision.allocation.candidate_by_user_slot[0, 1] == 0
    assert torch.equal(trace.allocation.candidate_by_user_slot[:, 1],torch.full((8,),-1))


def test_missing_harq_shortlist_fails_closed(monkeypatch):
    retry = (PublicHARQReservation(7, (2,), 0, 1, 80),)
    full=fullpool(valid=(0,2,5,7), eligible=(0,2,5))
    full.rbg[2,2]=0
    state=Phase4WorldState(2,None,full,retry,0)
    obs=from_phase4(full,(0,2,5))
    trace=run_trace(obs)
    with pytest.raises(ValueError,match='Mandatory HARQ UE'):
        invoke(monkeypatch,state,obs,trace)
    assert shortlist_with_required_retries(state,(0,2,5))[0] == 7


def test_temporal_provenance_and_identity_mismatch_fail_closed(monkeypatch):
    state, obs=setup()
    trace=run_trace(obs, decisions=((0,0,1),))
    with pytest.raises(ValueError,match='Causal observation'):
        invoke(monkeypatch,replace(state,tti_index=3),obs,trace)
    with pytest.raises(ValueError,match='Duplicate physical UE'):
        invoke(monkeypatch,state,obs,trace,mapping={0:8,2:8,5:9})
    with pytest.raises(ValueError,match='rank disagrees'):
        invoke(monkeypatch,state,obs,trace,rank=torch.full((1,12),2,dtype=torch.long))


def test_actor_new_data_on_reserved_band_rejected(monkeypatch):
    state, obs=setup()
    trace=run_trace(obs, decisions=((0,0,1),))
    state2=replace(state,retry_reservations=(PublicHARQReservation(2,(0,),0,2,90),))
    with pytest.raises(ValueError,match='new data on mandatory'):
        invoke(monkeypatch,state2,obs,trace)


def test_missing_report_routes_to_open_loop_for_physical_identity(monkeypatch):
    state, obs = setup()
    trace = run_trace(obs, decisions=((0, 0, 1),))
    obs = replace(obs, edge_valid=torch.zeros_like(obs.edge_valid))
    with pytest.raises(ValueError,match='validity differs'):
        invoke(monkeypatch,state,obs,trace)
    state=replace(state,tensors=replace(state.tensors,edge_valid=torch.zeros_like(state.tensors.edge_valid)))
    _, events = invoke(monkeypatch, state, obs, trace)
    assert events[0]['missing_edges'] == {(6, 0)}
