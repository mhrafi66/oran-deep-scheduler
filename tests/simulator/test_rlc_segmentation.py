"""RLC-style segmentation in Phase4PacketWorld (``rlc_segmentation=True``). No Sionna required.

A real RLC entity cuts one large SDU (for example a 16.7 kB XR frame) into segments that go out in
consecutive slots on different HARQ processes; the UE reassembles them. The legacy packet world
let a packet have only one transport block in flight, so a single large packet could use at most
one slot per HARQ round trip. These tests pin the new behaviour and its byte accounting.
"""
from __future__ import annotations

import random

import pytest

from oran_scheduler.simulator.phase4_packet_world import (
    HandoverTransfer, Phase4PacketWorld, harq_retry_process,
)
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival, QoSFlowSpec
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB


def build(*, processes=8, delay=2, attempts=3, deadline=50, segmentation=True):
    return Phase4PacketWorld(
        num_ues=1, origin_cell_id=3, seed=5,
        flows=[QoSFlowSpec(0, 'f', 89, 10, pdb_ttis=deadline)],
        feedback_delay_ttis=delay, max_transmissions=attempts, harq_processes=processes,
        rlc_segmentation=segmentation)


def send(w, amount, tbler, cap=None):
    w.execute_tti(transport_blocks=(DownlinkTB(0, cap or amount, tbler),),
                  planned_flow_bytes={(0, 'f'): amount})


def idle(w):
    w.execute_tti(transport_blocks=(), planned_flow_bytes={})


def test_one_large_packet_sends_a_segment_every_tti():
    w = build()
    obs = w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 300),))
    send(w, 100, 0.)
    obs = w.begin_tti(tti_index=1)
    # Legacy rule would offer 0 bytes here; RLC segmentation offers the 200 never-sent bytes.
    packet = obs.flows[0].packets[0]
    assert packet.eligible_unsent_bytes == 200 and packet.in_flight_unconfirmed_bytes == 100
    send(w, 100, 0.)
    obs = w.begin_tti(tti_index=2)                    # ACK of the first segment
    assert obs.flows[0].packets[0].confirmed_bytes == 100
    send(w, 100, 0.)
    w.begin_tti(tti_index=3); idle(w)
    obs = w.begin_tti(tti_index=4)
    assert [e.kind for e in obs.new_public_events].count('timely_completed') == 1
    assert w.records()[0].confirmed_bytes == 300 and w.totals()['timely_original_bytes'] == 300


def test_legacy_rule_is_kept_when_the_switch_is_off():
    w = build(segmentation=False)
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 300),))
    send(w, 100, 0.)
    obs = w.begin_tti(tti_index=1)
    assert obs.flows[0].packets[0].eligible_unsent_bytes == 0


def test_out_of_order_ack_completes_once_after_the_retransmission():
    w = build()
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 200),))
    send(w, 100, 1.)                                  # segment [0, 100): NACK
    w.begin_tti(tti_index=1)
    send(w, 100, 0.)                                  # segment [100, 200): ACK
    obs = w.begin_tti(tti_index=2)
    assert harq_retry_process(obs, 0).reserved_ranges[0].start == 0
    send(w, 100, 0.)                                  # retransmission of [0, 100)
    obs = w.begin_tti(tti_index=3)                    # [100, 200) ACKed first
    packet = obs.flows[0].packets[0]
    assert packet.confirmed_bytes == 100 and packet.eligible_unsent_bytes == 0
    assert not [e for e in obs.new_public_events if e.kind == 'timely_completed']
    idle(w)
    obs = w.begin_tti(tti_index=4)
    assert [e.kind for e in obs.new_public_events].count('timely_completed') == 1
    assert obs.flows[0].packets == ()


def test_a_given_up_segment_is_resent_before_new_bytes():
    w = build(attempts=1)
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 300),))
    send(w, 100, 1.)                                  # [0, 100) fails; one attempt allowed
    w.begin_tti(tti_index=1)
    send(w, 100, 0.)                                  # [100, 200)
    obs = w.begin_tti(tti_index=2)                    # HARQ gives up: [0, 100) becomes a gap
    assert obs.flows[0].packets[0].eligible_unsent_bytes == 200
    send(w, 150, 0.)                                  # takes the gap first, then [200, 250)
    obs = w.begin_tti(tti_index=3)
    ranges = [(r.start, r.end) for r in obs.harq[-1].reserved_ranges]
    assert ranges == [(0, 100), (200, 250)]
    idle(w)
    w.begin_tti(tti_index=4)
    send(w, 50, 0.)
    for t in (5, 6):
        w.begin_tti(tti_index=t); idle(w)
    assert w.totals()['timely_original_bytes'] == 300


def test_no_new_segment_after_the_deadline():
    w = build(deadline=3)                             # budget 3 TTIs: deadline_tti = 0 + 3 - 1 = 2
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 300),))
    send(w, 100, 0.)
    w.begin_tti(tti_index=1)
    send(w, 100, 0.)
    obs = w.begin_tti(tti_index=2)                    # last TTI of the budget: still sendable
    assert obs.flows[0].packets[0].eligible_unsent_bytes == 100
    send(w, 50, 0.)
    obs = w.begin_tti(tti_index=3)                    # past the deadline, the t=2 segment in flight
    assert obs.flows[0].packets[0].eligible_unsent_bytes == 0
    with pytest.raises(ValueError):
        send(w, 50, 0.)
    idle(w)
    w.begin_tti(tti_index=4); idle(w)                 # last segment ACKed, 50 bytes never sent
    w.begin_tti(tti_index=5); idle(w)
    assert w.totals()['failed_original_bytes'] == 300


def test_expired_packet_fails_once_even_with_segments_in_flight():
    w = build(deadline=3)
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 300),))
    send(w, 100, 1.)
    w.begin_tti(tti_index=1)
    send(w, 100, 0.)
    for t in range(2, 10):
        w.begin_tti(tti_index=t); idle(w)
    totals = w.totals()
    assert totals['failed_original_bytes'] == 300 and totals['unresolved_original_bytes'] == 0
    assert sum(e.kind == 'failed' for e in w.events()) == 1


def test_handover_forwards_the_in_order_prefix():
    w = build()
    w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'f', 300),))
    send(w, 100, 1.)                                  # [0, 100) will NACK
    w.begin_tti(tti_index=1)
    send(w, 100, 0.)                                  # [100, 200) will ACK
    w.begin_tti(tti_index=2); idle(w)
    w.begin_tti(tti_index=3); idle(w)                 # ACK of [100, 200) applied; [0, 100) awaits retry
    transfer = HandoverTransfer(import_tti=10)
    w.handover_out(0, transfer)
    w.begin_tti(tti_index=4); idle(w)
    # Only the in-order prefix (0 bytes) counts as delivered; the target resends the rest (lossless).
    assert [(h.original_size_bytes, h.confirmed_bytes) for h in transfer.packets] == [(300, 0)]
    target = build()
    target.handover_in(0, transfer)
    for t in range(0, 11):
        target.begin_tti(tti_index=t); idle(target)
    assert target.records()[0].confirmed_bytes == 0 and target.totals()['handed_out_original_bytes'] == 0


@pytest.mark.parametrize('seed', range(12))
def test_randomized_accounting_with_segmentation(seed):
    rng = random.Random(seed)
    w = Phase4PacketWorld(
        num_ues=2, origin_cell_id=1, seed=seed,
        flows=(QoSFlowSpec(0, 'a', 89, 10, pdb_ttis=12), QoSFlowSpec(0, 'b', 9, 50, pdb_ttis=30),
               QoSFlowSpec(1, 'c', 82, 10, pdb_ttis=8)),
        feedback_delay_ttis=rng.choice((2, 4)), max_transmissions=rng.choice((1, 2, 3)),
        harq_processes=rng.choice((2, 8)), rlc_segmentation=True)
    for t in range(80):
        arrivals = tuple(FlowPacketArrival(ue, flow, rng.randint(1, 400))
                         for ue, flow in ((0, 'a'), (0, 'b'), (1, 'c')) if t < 40 and rng.random() < .3)
        obs = w.begin_tti(tti_index=t, arrivals=arrivals)
        blocks, plan = [], {}
        for ue in (0, 1):
            retry = harq_retry_process(obs, ue)
            if retry is not None:
                if rng.random() < .8:                 # the scheduler may also skip a retry
                    blocks.append(DownlinkTB(ue, retry.payload_capacity_bytes, rng.choice((0., 1.))))
                    plan.update(dict(retry.planned_flow_bytes))
                continue
            if len([p for p in obs.harq if p.ue_index == ue]) >= obs.harq_processes:
                continue
            budget = rng.randint(20, 160)
            used = 0
            for f in obs.flows:
                if f.ue_index == ue and used < budget:
                    n = min(budget - used, f.eligible_unsent_bytes)
                    if n:
                        plan[f.key] = n
                        used += n
            if used:
                blocks.append(DownlinkTB(ue, budget, 1. if rng.random() < .3 else 0.))
        w.execute_tti(transport_blocks=blocks, planned_flow_bytes=plan)
        totals = w.totals()                           # checks the original-demand partition
        assert totals['acknowledged_unique_bytes'] <= totals['offered_original_bytes']
        for f in obs.flows:
            for p in f.packets:
                total = p.confirmed_bytes + p.eligible_unsent_bytes + p.in_flight_unconfirmed_bytes
                if t <= p.deadline_tti:
                    assert total == p.original_size_bytes
                else:                                 # past the deadline nothing new may be sent
                    assert p.eligible_unsent_bytes == 0 and total <= p.original_size_bytes
    confirms = {}
    for e in w.events():
        if e.kind == 'confirmed_range':
            confirms.setdefault(e.packet_id, []).append((e.start, e.end))
    for r in w.records():
        spans = sorted(confirms.get(r.offer.packet_id, []))
        for (a, b), (c, d) in zip(spans, spans[1:]):
            assert b <= c                             # every byte is confirmed at most once
        assert sum(b - a for a, b in spans) == r.confirmed_bytes
        if r.timely_completion_ack_tti is not None:
            assert r.confirmed_bytes == r.offer.size_bytes
            assert r.final_decode_tti <= r.offer.deadline_tti
    assert w.totals()['unresolved_original_bytes'] == 0
