"""Round 1 Phase IV causal packet/HARQ acceptance gates. No Sionna required."""
from __future__ import annotations

import pytest

from oran_scheduler.simulator.phase4_packet_world import (
    Phase4PacketWorld, Phase4PacketCellRunner,
)
from oran_scheduler.simulator.service_aware_traffic import (
    QoSFlowSpec, FlowPacketArrival,
)
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB


def build(*, deadline=10, delay=2, attempts=3, drop=True, cap=None):
    return Phase4PacketWorld(
        num_ues=1, origin_cell_id=7, seed=11,
        flows=[QoSFlowSpec(0, 'f', 1, 10, pdb_ttis=deadline,
                           max_queue_bytes=cap,
                           expiry_policy='drop' if drop else 'retain')],
        feedback_delay_ttis=delay, max_transmissions=attempts)


def step(w, t, *, arrivals=(), amount=0, tbler=0., cap=None):
    obs = w.begin_tti(tti_index=t, arrivals=arrivals)
    if amount:
        w.execute_tti(transport_blocks=(DownlinkTB(0, cap or max(64, amount), tbler),),
                      planned_flow_bytes={(0, 'f'): amount})
    else:
        w.execute_tti(transport_blocks=(), planned_flow_bytes={})
    return obs


def test_hidden_success_failure_are_indistinguishable_until_feedback():
    good, bad = build(), build()
    for w, p in ((good, 0.), (bad, 1.)):
        step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 100),),
             amount=60, tbler=p)
    public_success = step(good, 1)
    public_failure = step(bad, 1)
    assert public_success == public_failure
    assert public_success.flows[0].backlog_bytes == 100
    assert public_success.flows[0].in_flight_unconfirmed_bytes == 60
    assert public_success.flows[0].eligible_unsent_bytes == 40
    assert good.totals() == bad.totals()
    obs_good, obs_bad = step(good, 2), step(bad, 2)
    assert obs_good != obs_bad
    assert good.records()[0].confirmed_bytes == 60
    assert bad.records()[0].confirmed_bytes == 0
    assert obs_good.flows[0].eligible_unsent_bytes == 40
    assert obs_bad.harq[0].state == 'retransmit'


def test_decode_on_deadline_ack_two_slots_later_credits_once_at_ack():
    w = build(deadline=1, delay=2)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 100),), amount=100)
    assert w.totals()['timely_original_bytes'] == 0
    one = step(w, 1)
    assert not one.new_public_events
    assert w.totals()['failed_original_bytes'] == 0
    two = step(w, 2)
    assert tuple(e.kind for e in two.new_public_events) == ('confirmed_range', 'timely_completed')
    totals = w.totals()
    assert (totals['offered_original_bytes'], totals['timely_original_bytes'],
            totals['failed_original_bytes'], totals['unresolved_original_bytes']) == (100, 100, 0, 0)
    assert w.records()[0].timely_completion_ack_tti == 2
    assert w.records()[0].final_decode_tti == 0
    step(w, 3)
    assert w.totals()['timely_original_bytes'] == 100
    assert len([e for e in w.events() if e.kind == 'timely_completed']) == 1


def test_acknowledged_partial_packet_after_deadline_fails_whole_original():
    w = build(deadline=2)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 100),), amount=60)
    step(w, 1)
    ack = step(w, 2)
    assert [e.kind for e in ack.new_public_events] == ['confirmed_range', 'failed']
    assert w.totals()['acknowledged_unique_bytes'] == 60
    assert w.totals()['failed_original_bytes'] == 100
    assert w.totals()['timely_original_bytes'] == 0
    assert ack.total_backlog_bytes == 0


def test_failed_attempt_retransmits_exact_same_packet_ranges():
    w = build(deadline=10, delay=2, attempts=2)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 80),), amount=45, tbler=1.)
    step(w, 1)
    obs = w.begin_tti(tti_index=2)
    assert obs.harq[0].state == 'retransmit'
    with pytest.raises(ValueError, match='preserve'):
        w.execute_tti(transport_blocks=(DownlinkTB(0, 45, 0.),),
                      planned_flow_bytes={(0, 'f'): 45})
    with pytest.raises(ValueError, match='preserve'):
        w.execute_tti(transport_blocks=(DownlinkTB(0, 64, 0.),),
                      planned_flow_bytes={(0, 'f'): 44})
    w.execute_tti(transport_blocks=(DownlinkTB(0, 64, 0.),),
                  planned_flow_bytes={(0, 'f'): 45})
    step(w, 3)
    obs = step(w, 4)
    assert [e.kind for e in obs.new_public_events] == ['confirmed_range']
    confirmed = [e for e in w.events() if e.kind == 'confirmed_range']
    assert [(e.start, e.end) for e in confirmed] == [(0, 45)]
    assert w.totals()['acknowledged_unique_bytes'] == 45
    assert w.totals()['timely_original_bytes'] == 0
    assert w.totals()['pending_harq'] == 0


def test_two_fragments_of_one_packet_complete_once_with_distinct_offsets():
    w = build(deadline=6, delay=1)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 100),), amount=60)
    step(w, 1, amount=40)
    step(w, 2)
    spans = [e for e in w.events() if e.kind == 'confirmed_range']
    assert [(e.start, e.end) for e in spans] == [(0, 60), (60, 100)]
    assert len([e for e in w.events() if e.kind == 'timely_completed']) == 1
    assert w.totals()['timely_original_bytes'] == 100
    assert w.totals()['acknowledged_unique_bytes'] == 100


def test_two_identical_packets_cannot_swap_identity_after_failed_attempt():
    w = build(deadline=10, delay=1)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 20),
                         FlowPacketArrival(0, 'f', 20)), amount=20, tbler=1.)
    obs = w.begin_tti(tti_index=1)
    assert obs.harq[0].state == 'retransmit'
    assert [p.packet_id for p in obs.flows[0].packets] == [0, 1]
    w.execute_tti(transport_blocks=(DownlinkTB(0, 64, 0.),),
                  planned_flow_bytes={(0, 'f'): 20})
    step(w, 2)
    assert w.records()[0].confirmed_bytes == 20
    assert w.records()[1].confirmed_bytes == 0
    step(w, 3, amount=20)
    step(w, 4)
    assert [(e.packet_id, e.start, e.end) for e in w.events()
            if e.kind == 'confirmed_range'] == [(0, 0, 20), (1, 0, 20)]


def test_final_failure_of_expired_packet_does_not_count_partial_original():
    w = build(deadline=1, delay=2, attempts=3)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 100),), amount=60, tbler=1.)
    step(w, 1)
    obs = step(w, 2)
    assert [e.kind for e in obs.new_public_events] == ['failed']
    assert w.totals()['failed_original_bytes'] == 100
    assert w.totals()['unresolved_original_bytes'] == 0
    assert obs.harq == () and obs.total_backlog_bytes == 0


def test_overflow_tracks_full_original_demand_and_unique_identity():
    w = build(cap=100)
    o = step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 90),
                             FlowPacketArrival(0, 'f', 80)))
    assert [r.offer.packet_id for r in w.records()] == [0, 1]
    assert [r.offer.admitted for r in w.records()] == [True, False]
    assert w.totals()['offered_original_bytes'] == 170
    assert w.totals()['failed_original_bytes'] == 80
    assert o.total_backlog_bytes == 90


def test_retain_expired_packet_may_deliver_late_but_never_reward():
    w = build(deadline=1, delay=1, drop=False)
    step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 30),))
    obs = step(w, 1, amount=30)
    assert obs.flows[0].packets[0].failed_original
    step(w, 2)
    assert w.totals()['failed_original_bytes'] == 30
    assert w.totals()['timely_original_bytes'] == 0
    assert w.records()[0].late_completion_ack_tti == 2
    assert w.records()[0].confirmed_bytes == 30


def test_validation_failures_do_not_advance_rng_or_public_state():
    w = build()
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 20),))
    with pytest.raises(ValueError, match='capacity'):
        w.execute_tti(transport_blocks=(DownlinkTB(0, 4, 0.),),
                      planned_flow_bytes={(0, 'f'): 10})
    with pytest.raises(ValueError, match='eligible'):
        w.execute_tti(transport_blocks=(DownlinkTB(0, 80, 0.),),
                      planned_flow_bytes={(0, 'f'): 40})
    assert w.totals()['attempts'] == 0
    assert w.records()[0].confirmed_bytes == 0
    w.execute_tti(transport_blocks=(DownlinkTB(0, 80, 0.),),
                  planned_flow_bytes={(0, 'f'): 20})


def test_reset_replays_complete_trace():
    w = build(deadline=2)
    def run():
        step(w, 0, arrivals=(FlowPacketArrival(0, 'f', 15),), amount=15, tbler=.45)
        step(w, 1)
        step(w, 2)
        return w.records(), w.events(), w.totals()
    first = run()
    w.reset()
    assert run() == first


def test_flow_and_cell_identity_are_retained():
    w = Phase4PacketWorld(num_ues=2, origin_cell_id=13,
        flows=(QoSFlowSpec(0, 'a', 1, 10), QoSFlowSpec(1, 'b', 9, 50)))
    o = w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'a', 10),
                                           FlowPacketArrival(1, 'b', 20)))
    assert [f.key for f in o.flows] == [(0, 'a'), (1, 'b')]
    assert [(r.offer.origin_cell_id, r.offer.ue_index, r.offer.five_qi)
            for r in w.records()] == [(13, 0, 1), (13, 1, 9)]
    w.execute_tti(transport_blocks=(), planned_flow_bytes={})


def test_existing_grant_assembler_can_feed_causal_world():
    torch = pytest.importorskip('torch')
    from oran_scheduler.schedulers.allocation import CellAllocation
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.simulator.service_aware_nr_grants import (
        NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion, WholeGrantLink,
    )
    w = build(deadline=4, delay=1)
    grants = NRGrantAssembler(bandwidth=NRBandwidthPart(3, 1),
        region=PDSCHDataRegion(), channel_num_prbs=3,
        tbs_backend=lambda specs: [64 * 8] * len(specs))
    def policy(obs):
        is_ready = not obs.harq and obs.flows[0].eligible_unsent_bytes > 0
        allocation = CellAllocation(torch.tensor([[0, 0, 0] if is_ready else [-1, -1, -1]],
                                                  dtype=torch.long))
        return DownlinkSchedulingDecision(allocation, (0,), None)
    def link(obs, decision):
        active = int(decision.allocation.candidate_by_user_slot[0, 0]) == 0
        return {0: WholeGrantLink(0, (0, 1, 2), 20, 0., 1)} if active else {}
    def pack(obs, decision, tbs):
        return {(0, 'f'): min(64, obs.flows[0].eligible_unsent_bytes)} if tbs else {}
    runner = Phase4PacketCellRunner(world=w, grants=grants,
        policy=policy, link_provider=link, flow_packer=pack)
    a, b = runner.step(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 30),))
    assert a.total_backlog_bytes == 30 and b.scheduled_tb_count == 1
    a, b = runner.step(tti_index=1)
    assert [e.kind for e in a.new_public_events] == ['confirmed_range', 'timely_completed']
    assert b.scheduled_tb_count == 0
    assert w.totals()['timely_original_bytes'] == 30


def test_randomized_accounting_across_packets_flows_and_retries():
    import random
    for seed in range(10):
        rng = random.Random(seed)
        w = Phase4PacketWorld(num_ues=2, origin_cell_id=9, seed=seed,
            flows=(QoSFlowSpec(0, 'a', 1, 10, pdb_ttis=5),
                   QoSFlowSpec(0, 'b', 9, 50, pdb_ttis=8),
                   QoSFlowSpec(1, 'c', 1, 10, pdb_ttis=6)),
            feedback_delay_ttis=2, max_transmissions=2)
        for t in range(55):
            arrivals = tuple(FlowPacketArrival(ue, flow, rng.randint(1, 40))
                             for ue, flow in ((0, 'a'), (0, 'b'), (1, 'c'))
                             if t < 25 and rng.random() < .4)
            obs = w.begin_tti(tti_index=t, arrivals=arrivals)
            blocks, plan = [], {}
            for ue in (0, 1):
                proc = next((x for x in obs.harq if x.ue_index == ue), None)
                if proc and proc.state == 'retransmit':
                    blocks.append(DownlinkTB(ue, proc.payload_capacity_bytes,
                                             1. if rng.random() < .35 else 0.))
                    plan.update(dict(proc.planned_flow_bytes))
                elif proc is None:
                    budget = 30
                    for f in obs.flows:
                        if f.ue_index == ue and budget:
                            n = min(budget, f.eligible_unsent_bytes)
                            if n:
                                plan[f.key] = n
                                budget -= n
                    if budget < 30:
                        blocks.append(DownlinkTB(ue, 30,
                                                 1. if rng.random() < .35 else 0.))
            w.execute_tti(transport_blocks=blocks, planned_flow_bytes=plan)
            totals = w.totals()  # independently checks original-demand partition
            assert totals['acknowledged_unique_bytes'] <= totals['offered_original_bytes']
        confirms = {}
        for e in w.events():
            if e.kind == 'confirmed_range':
                confirms.setdefault(e.packet_id, []).append((e.start, e.end))
        rows = w.records()
        for r in rows:
            spans = sorted(confirms.get(r.offer.packet_id, []))
            cursor = 0
            for begin, end in spans:
                assert begin == cursor and end > begin
                cursor = end
            assert cursor == r.confirmed_bytes
        totals = w.totals()
        assert totals['offered_original_bytes'] == sum(r.offer.size_bytes for r in rows)
        assert (totals['timely_original_bytes'] + totals['failed_original_bytes']
                + totals['unresolved_original_bytes']) == totals['offered_original_bytes']


# --- multiple HARQ processes (step 2) ---

from oran_scheduler.simulator.phase4_packet_world import (  # noqa: E402
    harq_free_process, harq_new_data_blocked, harq_retry_process,
)


def build_multi(processes, *, delay=2):
    return Phase4PacketWorld(
        num_ues=1, origin_cell_id=7, seed=11,
        flows=[QoSFlowSpec(0, 'f', 1, 10, pdb_ttis=50)],
        feedback_delay_ttis=delay, max_transmissions=3, harq_processes=processes)


def send(w, amount, tbler, cap=64):
    w.execute_tti(transport_blocks=(DownlinkTB(0, cap, tbler),), planned_flow_bytes={(0, 'f'): amount})


def two_packets():
    return (FlowPacketArrival(0, 'f', 40), FlowPacketArrival(0, 'f', 40))


def test_stop_and_wait_blocks_new_data_until_feedback():
    w = build_multi(1)
    w.begin_tti(tti_index=0, arrivals=two_packets())
    send(w, 40, 0.)
    obs = w.begin_tti(tti_index=1)
    assert harq_new_data_blocked(obs, 0) and harq_free_process(obs, 0) is None
    with pytest.raises(ValueError):
        send(w, 40, 0.)


def test_second_process_serves_another_packet_while_first_awaits_feedback():
    w = build_multi(3)
    obs = w.begin_tti(tti_index=0, arrivals=two_packets())
    assert obs.harq_processes == 3
    send(w, 40, 0.)
    obs = w.begin_tti(tti_index=1)
    assert not harq_new_data_blocked(obs, 0) and harq_free_process(obs, 0) == 1
    # The packet in flight offers no bytes to a new TB; the other packet offers all 40.
    assert sorted(p.eligible_unsent_bytes for p in obs.flows[0].packets) == [0, 40]
    send(w, 40, 0.)
    obs = w.begin_tti(tti_index=2)
    assert [p.process_id for p in obs.harq] == [1]           # process 0 was ACKed at t=2
    assert sum(e.kind == 'timely_completed' for e in obs.new_public_events) == 1


def test_out_of_order_ack_and_retry_priority():
    w = build_multi(2)
    w.begin_tti(tti_index=0, arrivals=two_packets())
    send(w, 40, 1.)                      # process 0: will NACK
    w.begin_tti(tti_index=1)
    send(w, 40, 0.)                      # process 1: will ACK
    obs = w.begin_tti(tti_index=2)       # NACK of process 0 arrives
    retry = harq_retry_process(obs, 0)
    assert retry is not None and retry.process_id == 0 and harq_new_data_blocked(obs, 0)
    with pytest.raises(ValueError):      # the UE's one TB this TTI must be the retransmission
        send(w, 40, 0., cap=80)
    send(w, 40, 0.)                      # retransmission, same capacity and payload
    obs = w.begin_tti(tti_index=3)       # ACK of process 1 arrives before process 0's retry ACK
    done = [e.packet_id for e in obs.new_public_events if e.kind == 'timely_completed']
    assert done == [1]
    w.execute_tti(transport_blocks=(), planned_flow_bytes={})
    obs = w.begin_tti(tti_index=4)
    assert [e.packet_id for e in obs.new_public_events if e.kind == 'timely_completed'] == [0]
    assert obs.harq == ()


def test_single_process_observation_is_unchanged_by_multi_process_code():
    # With one process a packet in flight still reports its remaining bytes as eligible (legacy features).
    w = build_multi(1)
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 100),))
    send(w, 40, 0.)
    obs = w.begin_tti(tti_index=1)
    assert obs.flows[0].packets[0].eligible_unsent_bytes == 60
