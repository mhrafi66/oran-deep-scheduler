"""Round 3 gates: original demands, event timing, closed cohort and PHY handoff.

All numbers are a manually verifiable two-UE / forty-row integer fixture.
No Sionna is needed for these public-event contract tests.
"""
from __future__ import annotations

import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.phase4_objective import Phase4DualController
from oran_scheduler.simulator.phase4_observation import PublishedRadioTensors
from oran_scheduler.simulator.phase4_training_world import (
    Phase4TrainingWorld, Phase4CohortConfig,
)
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_nr_grants import (
    NRBandwidthPart, PDSCHDataRegion, NRGrantAssembler, WholeGrantLink,
)
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival


def decision(*, candidate=0, ue=0, select=True, flow_bytes=None):
    slots = torch.full((1, 18), -1, dtype=torch.long)
    if select:
        slots[0, 0] = candidate
    return DownlinkSchedulingDecision(CellAllocation(slots), (ue,), flow_bytes)


def dummy_radio(public):
    ue = torch.zeros(40, 4)
    valid = torch.zeros(40, dtype=torch.bool)
    valid[0] = True
    ue[0] = torch.tensor([0.4, 0.5, 0.5, min(1., public.tti_index / 32.)])
    edge = torch.zeros(40, 18, 8)
    edge_valid = torch.zeros(40, 18, dtype=torch.bool)
    edge_valid[0] = True
    edge[0, :, 5] = 1.
    edge[0, :, 7] = 1.
    rbg = torch.zeros(18, 6)
    rbg[:, 2] = 1.
    return PublishedRadioTensors(0, ue, valid, edge, edge_valid,
                                 torch.zeros(18, 40, 40, 4), rbg,
                                 'published:deterministic-test-fixture')


def make(*, flows=None, classes=None, max_queue=None, feedback=1,
         tbler=0., radio=True, max_deadline=2, max_ack=2, inject=1,
         link_provider=None, admitted_ues=None, max_payload_bytes=128):
    if flows is None:
        flows = [QoSFlowSpec(0, 'a', 1, 10, pdb_ttis=max_deadline,
                             max_queue_bytes=max_queue)]
    if classes is None:
        classes = {f.key: i % 3 for i, f in enumerate(flows)}
    world = Phase4PacketWorld(
        num_ues=40, flows=flows, seed=1,
        feedback_delay_ttis=feedback, max_transmissions=3,
    )
    grants = NRGrantAssembler(
        bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(),
        channel_num_prbs=18,
        tbs_backend=lambda shapes: [max_payload_bytes * 8 for _ in shapes],
    )

    def fake_link(public, action, retries):
        a = action.allocation.candidate_by_user_slot
        scheduled = tuple(i for i in range(len(action.queue_ue_by_candidate))
                          if bool((a == i).any()))
        return {i: WholeGrantLink(i, tuple(int(x) for x in torch.nonzero((a == i).any(dim=0)).flatten().tolist()),
                                  0, tbler)
                for i in scheduled}

    env = Phase4TrainingWorld(
        packet_world=world, grants=grants, class_by_flow=classes,
        link_provider=link_provider or fake_link,
        radio_provider=dummy_radio if radio else None,
        config=Phase4CohortConfig(inject, max_deadline, max_ack),
        admitted_ues=admitted_ues, require_radio_for_step=radio,
    )
    return env


def finish(env, *, preferred_ue=0, first=None):
    while env.closed is None:
        t = env.state.tti_index
        use = first if t == 0 and first is not None else decision(ue=preferred_ue, select=False)
        env.step(decision=use)
    return env.closed


def test_delayed_ack_exact_reward_cost_components_and_closure():
    env = make(feedback=2, max_deadline=2)
    start = env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 100)])
    assert start.tti_index == 0
    assert start.tensors.ue_valid.sum() == 1
    assert start.tensors.eligible[0]
    assert start.tensors.packet_valid[0, 0]
    assert start.tensors.ue.shape == (40, 16)
    assert start.tensors.packet.shape == (40, 4, 14)
    assert start.tensors.history.shape == (40, 8, 6)
    assert start.tensors.edge.shape == (40, 18, 8)
    assert start.tensors.pair.shape == (18, 40, 40, 4)
    assert start.tensors.rbg.shape == (18, 6)
    assert start.tensors.global_features.shape == (12,)
    assert start.tensors.prefix.shape == (18, 10, 5)
    start.require_training_ready()
    first = env.step(decision=decision(), prefix_count=8)
    assert first.reward == 0.
    assert len(first.costs) == 43
    assert first.initialization_feedback[1] == pytest.approx(.8 * 100 * 8 / 1e6)
    assert first.costs == (0.,)*43
    assert first.initialization_feedback[41] == pytest.approx(-.05 * 100 * 8 / 1e6)
    assert first.scheduled.scheduled_tb_count == 1
    assert first.next_state.tti_index == 1
    assert first.next_state.packets.flows[0].backlog_bytes == 100
    assert first.next_state.packets.flows[0].in_flight_unconfirmed_bytes == 100
    assert first.next_state.packets.harq[0].reserved_ranges[0].size_bytes == 100
    second = env.step(decision=decision(select=False))
    assert second.tti_index == 1 and second.feedback_tti == 2
    assert second.reward == pytest.approx(100 * 8 / 1e6)
    assert second.costs[0] == pytest.approx(-100 * 8 / 1e6)
    assert env.state.tti_index == 2
    ack = env.step(decision=decision(select=False))
    assert ack.tti_index == 2
    assert ack.reward == 0.
    assert ack.costs[0] == 0.
    assert all(x == 0 for x in ack.costs[1:])
    final = finish(env)
    assert final.original_packet_count == 1
    assert final.offered_bytes == 100 and final.timely_bytes == 100 and final.failed_bytes == 0
    assert final.reward == pytest.approx(.0008)
    assert final.costs[0] == pytest.approx(-.00016)
    assert final.costs[40] == pytest.approx(-.00004)
    assert final.costs[1] == final.costs[2] == final.costs[3] == 0
    assert env.packet_world.totals()['unresolved_original_bytes'] == 0


def test_expired_retry_nack_does_not_stall_cohort():
    env = make(tbler=1., feedback=1, max_deadline=2)
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 100)])
    env.step(decision=decision())
    assert env.state.packets.harq[0].state == 'retransmit'
    env.step(decision=decision(select=False))  # Intentionally leave NACK unserved
    assert env.state.tti_index == 2
    assert env.state.packets.harq == ()  # Must release publicly known expired retry
    final = finish(env)
    assert final.offered_bytes == 100
    assert final.timely_bytes == 0
    assert final.failed_bytes == 100
    assert final.costs[0] == pytest.approx(.8 * 100 * 8 / 1e6)
    assert final.costs[40] == pytest.approx(.95 * 100 * 8 / 1e6)


def test_overflow_and_excluded_ue_debt_not_erased():
    flows = [QoSFlowSpec(0, 'a', 1, 10, pdb_ttis=2),
             QoSFlowSpec(1, 'b', 2, 10, pdb_ttis=2, max_queue_bytes=50)]
    env = make(flows=flows, classes={(0, 'a'): 0, (1, 'b'): 2}, admitted_ues=[0, 1])
    state = env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 10),
                                            FlowPacketArrival(1, 'b', 100)])
    assert state.tensors.ue_valid.sum() == 2
    assert state.tensors.eligible[1] == 0
    assert state.tensors.ue[1, 7] > 0
    result = env.step(decision=decision(select=False))
    assert result.initialization_feedback[2] == pytest.approx(.8 * 100 * 8 / 1e6)
    final = finish(env)
    assert final.offered_bytes == 110
    assert final.failed_bytes == 110
    assert final.offered_by_ue[1] == 100
    assert final.failed_by_class[2] == 100
    assert final.costs[1] == pytest.approx(.8 * 100 * 8 / 1e6)
    assert final.costs[42] == pytest.approx(.8 * 100 * 8 / 1e6)


def test_radio_missing_is_explicit_and_not_silent_fake_csi():
    env = make(radio=False)
    state = env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 30)])
    assert not state.tensors.radio_complete
    assert not bool(state.tensors.edge_valid.any())
    assert not bool(state.tensors.pair.any())
    with pytest.raises(RuntimeError, match='NOT a trainable actor'):
        state.require_training_ready()
    finish(env)


def test_feature_history_does_not_advance_with_prefix_count():
    a, b = make(), make()
    for e in (a, b):
        e.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 10)])
    one = a.step(decision=decision(), prefix_count=0)
    other = b.step(decision=decision(), prefix_count=20)
    assert one.tti_index == other.tti_index == 0
    assert one.reward == other.reward
    assert one.costs == other.costs
    assert torch.equal(one.next_state.tensors.history, other.next_state.tensors.history)
    assert one.next_state.packets == other.next_state.packets


def test_retransmission_must_preserve_physical_grant_and_mcs():
    def changed_mcs(public, action, retries):
        rbgs = tuple(int(i) for i in torch.nonzero(
            (action.allocation.candidate_by_user_slot == 0).any(dim=0)
        ).flatten().tolist())
        return {0: WholeGrantLink(0, rbgs, 1 if public.tti_index > 0 else 0, 0.8)} if rbgs else {}
    env = make(link_provider=changed_mcs)
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 80)])
    env.step(decision=decision())
    # With probability of failure=0.8 and random seed=1 (random draws 0.134...), NACK at t=1.
    assert env.state.packets.harq[0].state == 'retransmit'
    with pytest.raises(ValueError, match='preserve RBGs, rank, MCS'):
        env.step(decision=decision())


def test_duplicate_event_is_rejected_without_updating_ledger():
    from oran_scheduler.simulator.phase4_objective import Phase4ObjectiveLedger
    from oran_scheduler.simulator.phase4_packet_world import PacketEvent, PacketOffer
    ledger = Phase4ObjectiveLedger(num_ues=40, class_by_flow={(0, 'a'): 0})
    offer = PacketOffer(0, 0, 0, 'a', 1, 100, 0, 3, True)
    with pytest.raises(ValueError, match='Duplicate'):
        ledger.accept(tti_index=0, events=(PacketEvent(0, 0, 'offered', 100),
                                            PacketEvent(0, 0, 'offered', 100)),
                      offer_lookup={0: offer})
    assert ledger.last_tti == -1
    ledger.accept(tti_index=0, events=(PacketEvent(0, 0, 'offered', 100),),
                  offer_lookup={0: offer})
    assert ledger.offered_by_ue[0] == 100


def test_dual_freezes_until_four_closed_cohorts_and_persists_costs():
    env = make()
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 10)])
    finish(env)
    closed = env.closed
    dual = Phase4DualController(num_ues=40)
    before = dual.snapshot()
    assert len(before[0]) == 43
    with pytest.raises(ValueError, match='Insufficient'):
        dual.update_closed(fresh_cohorts_by_cell=[[closed]], cohort_ids_by_cell=[['a']])
    assert dual.version == 0 and dual.snapshot() == before
    with pytest.raises(ValueError, match='Repeated cohort'):
        dual.update_closed(fresh_cohorts_by_cell=[[closed]*4], cohort_ids_by_cell=[['a']*4])
    after = dual.update_closed(fresh_cohorts_by_cell=[[closed]*4],
                               cohort_ids_by_cell=[['seed-1','seed-2','seed-3','seed-4']])
    assert dual.version == 1
    assert after[0][0] > before[0][0]
    assert after[0][40] > before[0][40]


def test_cannot_inject_demand_in_drain():
    env = make(inject=1)
    env.reset()
    with pytest.raises(ValueError, match='drain'):
        env.step(decision=decision(select=False),
                 next_arrivals=[FlowPacketArrival(0, 'a', 10)])


def test_finite_deadline_and_clock_required():
    flows = [QoSFlowSpec(0, 'a', 1, 10, pdb_ttis=None)]
    with pytest.raises(ValueError, match='finite bounded'):
        make(flows=flows)
    with pytest.raises(ValueError, match='0.5 ms'):
        Phase4CohortConfig(1, 2, 2, .001)


def test_wrong_ue_and_duplicate_candidate_caught():
    env = make()
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 10)])
    with pytest.raises(ValueError, match='Duplicate'):
        env.step(decision=DownlinkSchedulingDecision(
            CellAllocation(torch.full((1,18),-1)), (0,0), None))


def test_offer_after_failed_packet_does_not_resurrect_earlier_packet():
    env = make(tbler=1., max_deadline=1, max_ack=1)
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 15)])
    env.step(decision=decision())
    assert env.state.packets.flows[0].backlog_bytes == 0
    assert any(e.kind == "failed" for e in env.state.packets.new_public_events)
    final = finish(env)
    assert final.offered_bytes == final.failed_bytes == 15
    assert final.timely_bytes == 0


def test_public_retry_metadata_enables_identical_fixed_grant_retransmission():
    def link(public, decision, retries):
        assigned = (0,) if bool((decision.allocation.candidate_by_user_slot == 0).any()) else ()
        return {0: WholeGrantLink(0, assigned, 0, 1. if public.tti_index == 0 else 0.)} if assigned else {}
    env = make(link_provider=link, max_deadline=3, max_ack=2)
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 40)])
    env.step(decision=decision())
    assert env.state.packets.harq[0].state == 'retransmit'
    res = env.state.retry_reservations[0]
    assert res.ue_index == 0 and res.rbgs == (0,) and res.mcs_index == 0
    assert env.state.tensors.rbg[0, 2] == 0  # reserved for retry, no new data
    assert env.state.tensors.edge[0, 0, 7] == 0
    env.step(decision=decision())
    assert env.state.packets.harq == ()  # ACK matured at the next public boundary
    assert any(e.kind == 'timely_completed' for e in env.state.packets.new_public_events)
    final = finish(env)
    assert final.timely_bytes == 40 and final.failed_bytes == 0
    assert env.packet_world.totals()['attempts'] == 2


def test_dual_version_must_remain_fixed_through_cohort():
    env = make()
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 10)])
    # This directly imitates a wrong optimization controller updating mid-episode.
    env.dual.version += 1
    with pytest.raises(RuntimeError, match='Dual multipliers changed'):
        env.step(decision=decision(select=False))


def test_two_grants_and_two_acks_complete_only_once_with_exact_ranges():
    env = make(feedback=1, max_deadline=3, max_ack=2,
               max_payload_bytes=60)
    env.reset(initial_arrivals=[FlowPacketArrival(0, 'a', 100)])
    first = env.step(decision=decision())
    assert first.scheduled.scheduled_original_payload_bytes == 60
    assert first.next_state.packets.flows[0].in_flight_unconfirmed_bytes == 0
    assert first.next_state.packets.flows[0].packets[0].confirmed_bytes == 60
    second = env.step(decision=decision())
    assert first.reward == 0.  # 60/100 acknowledged, still no whole-packet credit
    assert second.reward == pytest.approx(100*8/1e6)
    assert second.scheduled.scheduled_original_payload_bytes == 40
    third = env.step(decision=decision(select=False))
    assert third.reward == 0.  # already credited at preceding transition ending at 2
    final = finish(env)
    assert final.timely_bytes == 100 and final.failed_bytes == 0
    ranges = [(e.start, e.end) for e in env.packet_world.events()
              if e.kind == 'confirmed_range']
    assert ranges == [(0, 60), (60, 100)]
    assert env.packet_world.totals()['acknowledged_unique_bytes'] == 100
