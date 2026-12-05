"""Handover (step 2d): lossless packet forwarding between cells and the A3 trigger. No Sionna required."""
from __future__ import annotations

import math

import pytest
import torch

from oran_scheduler.simulator.phase4_handover import A3Trigger
from oran_scheduler.simulator.phase4_objective import Phase4ObjectiveLedger
from oran_scheduler.simulator.phase4_packet_world import HandoverTransfer, Phase4PacketWorld
from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival, QoSFlowSpec
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB


class Cell:
    """A packet world plus its objective ledger, stepped one TTI at a time."""

    def __init__(self, cid, *, pdb=50, cap=None):
        self.w = Phase4PacketWorld(
            num_ues=2, origin_cell_id=cid, seed=3 + cid,
            flows=[QoSFlowSpec(u, 'f', 1, 10, pdb_ttis=pdb, max_queue_bytes=cap) for u in range(2)],
            feedback_delay_ttis=2, max_transmissions=3)
        self.ledger = Phase4ObjectiveLedger(num_ues=2, class_by_flow={(0, 'f'): 0, (1, 'f'): 0})

    def begin(self, t, arrivals=()):
        obs = self.w.begin_tti(tti_index=t, arrivals=arrivals)
        self.ledger.accept(tti_index=t, events=obs.new_public_events,
                           offer_lookup=self.w.event_offers(obs.new_public_events))
        return obs

    def send(self, ue=None, amount=0, tbler=0.):
        if amount:
            self.w.execute_tti(transport_blocks=(DownlinkTB(ue, 64, tbler),), planned_flow_bytes={(ue, 'f'): amount})
        else:
            self.w.execute_tti(transport_blocks=(), planned_flow_bytes={})


def kinds(obs):
    return [e.kind for e in obs.new_public_events]


def test_queue_partial_packet_and_detached_arrivals_are_forwarded_losslessly():
    a, b = Cell(0), Cell(1)
    a.begin(0, (FlowPacketArrival(0, 'f', 40), FlowPacketArrival(0, 'f', 40)))
    a.send(0, 30)                        # 30 bytes of packet 0, ACKed at t = 2
    b.begin(0); b.send()
    a.begin(1); a.send()
    b.begin(1); b.send()
    transfer = HandoverTransfer(import_tti=5)
    a.w.handover_out(0, transfer)
    b.w.handover_in(1, transfer)
    obs = a.begin(2)                     # ACK first, then the queue leaves
    assert kinds(obs) == ['confirmed_range', 'handed_out', 'handed_out']
    assert obs.flows[0].packets == ()
    a.send(); b.begin(2); b.send()
    obs = a.begin(3, (FlowPacketArrival(0, 'f', 20),))   # arrives while detached: forwarded
    assert kinds(obs) == ['offered', 'handed_out']
    a.send(); b.begin(3); b.send()
    for t in (4, 5):
        a.begin(t); a.send()
    b.begin(4); b.send()
    obs = b.begin(5)
    assert kinds(obs) == ['handed_in'] * 3
    queue = obs.flows[1].packets
    assert [(p.original_size_bytes, p.confirmed_bytes) for p in queue] == [(40, 30), (40, 0), (20, 0)]
    assert [p.arrival_tti for p in queue] == [0, 0, 3] and [p.deadline_tti for p in queue] == [49, 49, 52]
    b.send(1, 10)                        # the rest of packet 0
    b.begin(6); b.send()
    a.begin(6); a.send()
    obs = b.begin(7)                     # sent at t = 5, ACK two TTIs later
    assert kinds(obs) == ['confirmed_range', 'timely_completed']
    assert (obs.new_public_events[0].start, obs.new_public_events[0].end) == (30, 40)
    # Source: 100 bytes offered, all handed out. Target: 100 handed in, 40 timely so far.
    ta, tb = a.w.totals(), b.w.totals()
    assert ta['offered_original_bytes'] == ta['handed_out_original_bytes'] == 100
    assert tb['offered_original_bytes'] == 100 and tb['timely_original_bytes'] == 40
    assert a.w.handed_out_bytes == b.w.handed_in_bytes == 100


def test_source_ledger_closes_with_handed_out_bytes():
    a = Cell(0)
    a.begin(0, (FlowPacketArrival(0, 'f', 40),))
    a.send(0, 40, tbler=1.)              # in flight, NACK due at t = 2
    a.w.handover_out(0, HandoverTransfer(import_tti=4))
    obs = a.begin(1)                     # HARQ abandoned, bytes forwarded unconfirmed
    assert kinds(obs) == ['handed_out'] and obs.harq == ()
    a.send()
    closed = a.ledger.close(rows=a.w.records())
    assert closed.offered_bytes == 40 and closed.handed_out_bytes == 40 and closed.timely_bytes == 0


def test_packet_that_expires_during_the_interruption_fails_in_the_target():
    a, b = Cell(0, pdb=3), Cell(1, pdb=3)
    a.begin(0, (FlowPacketArrival(0, 'f', 40),)); a.send()
    b.begin(0); b.send()
    transfer = HandoverTransfer(import_tti=6)
    a.w.handover_out(0, transfer)
    b.w.handover_in(0, transfer)
    for t in range(1, 6):
        a.begin(t); a.send()
        b.begin(t); b.send()
    obs = b.begin(6)
    assert kinds(obs) == ['handed_in', 'failed']
    b.send()
    assert b.w.totals()['failed_original_bytes'] == 40


def test_queue_cap_applies_to_the_forwarded_backlog():
    a = Cell(0, cap=100)
    a.begin(0, (FlowPacketArrival(0, 'f', 60),)); a.send()
    a.w.handover_out(0, HandoverTransfer(import_tti=9))
    a.begin(1); a.send()
    obs = a.begin(2, (FlowPacketArrival(0, 'f', 60),))
    assert kinds(obs) == ['offered', 'overflow', 'failed']


def test_import_into_a_busy_slot_is_refused():
    a = Cell(0)
    a.begin(0, (FlowPacketArrival(1, 'f', 40),)); a.send()
    with pytest.raises(ValueError):
        a.w.handover_in(1, HandoverTransfer(import_tti=3))


def test_a3_needs_hysteresis_for_the_whole_time_to_trigger():
    a3 = A3Trigger(ues=2, active_cells=3, hysteresis_db=3.0, ttt_ms=2.0)   # TTT = 4 TTIs
    serving = torch.tensor([0, 0])
    ok = torch.tensor([True, True])
    rsrp = torch.tensor([[-80., -78., -90.],      # UE 0: only 2 dB better, never fires
                         [-80., -76., -90.]])     # UE 1: 4 dB better
    fired = [a3.step(t, rsrp, serving, ok) for t in range(6)]
    assert fired[:4] == [[], [], [], []] and fired[4] == [(1, 1)]
    # Condition broken at t = 6 restarts the timer.
    a3.step(6, torch.tensor([[-80., -78., -90.], [-80., -79., -90.]]), serving, ok)
    assert a3.step(7, rsrp, serving, ok) == []
    assert a3.step(11, rsrp, serving, ok) == [(1, 1)]
    # A different best neighbour restarts the timer; ineligible UEs never fire.
    a3.reset_ue(1)
    a3.step(20, rsrp, serving, ok)
    swap = torch.tensor([[-80., -78., -90.], [-80., -90., -70.]])
    assert a3.step(23, swap, serving, ok) == []
    assert a3.step(27, swap, serving, torch.tensor([True, False])) == []
    nan = torch.tensor([[math.nan, -70., -90.], [-80., -76., -90.]])
    assert a3.step(40, nan, serving, ok) == []


def test_handover_settings_are_validated():
    with pytest.raises(ValueError):
        RadioFidelity(handover=True)                  # needs the all-cell CSI-RS measurement
    with pytest.raises(ValueError):
        RadioFidelity(interference_aware_csi=True, handover=True, handover_interruption_ms=0.)
    f = RadioFidelity(interference_aware_csi=True, handover=True)
    assert f.handover_ttt_ms == 160. and f.handover_hysteresis_db == 3.
    assert RadioFidelity().is_legacy


def test_system_level_preset_is_realistic_plus_step2():
    from dataclasses import replace
    f = RadioFidelity.system_level()
    assert f.handover and f.harq_chase_combining and f.mobility_update_m == 0.5
    # Only the three step-2 switches differ from realistic(); realistic() itself is unchanged.
    assert replace(f, handover=False, harq_chase_combining=False, mobility_update_m=0.) == RadioFidelity.realistic()
    assert not RadioFidelity.realistic().handover
