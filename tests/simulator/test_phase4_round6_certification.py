"""Round-6 acceptance tests: 21 active local worlds and exact event ledgers.

The synthetic PHY and capacity callback are explicitly mocked; the GPU
acceptance script separately exercises actual Sionna channels and NR TBS.
"""
from __future__ import annotations


import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
from oran_scheduler.simulator.phase4_joint_world import LocalCell, Phase4JointWorld
from oran_scheduler.simulator.phase4_causal_phy import FrozenRBG, FrozenTransmitPlan
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_nr_grants import NRGrantAssembler, NRBandwidthPart, PDSCHDataRegion, WholeGrantLink
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
from oran_scheduler.simulator import phase4_coupled_phy as cp
from oran_scheduler.simulator import phase4_joint_world as jw


def _fake_sinr(h, w, power, noise, cov):
    proj = torch.einsum('sfirt,tl->sfirl', h, w)[..., 0, 0, 0]
    interference = cov[..., 0, 0, 0].real if cov is not None else 0.
    return (power * proj.abs().square() / (noise + interference)).unsqueeze(-1)


def _fake_links(*, plan, outcome, config, forced_mcs_by_candidate):
    # Not a PHY abstraction. Deterministic, lossless TB sizes for the ledger test.
    return {b.candidate_positions[0]: WholeGrantLink(
        b.candidate_positions[0], (b.rbg_index,),
        forced_mcs_by_candidate.get(b.candidate_positions[0], 0), 0.0,
        num_layers=1,
    ) for b in plan.bands}


def _tx(cell, t):
    band = FrozenRBG(
        rbg_index=0, candidate_positions=(0,), physical_ues=(cell,),
        layer_ue_position=torch.tensor([0]),
        precoder=torch.ones((1, 1), dtype=torch.complex64),
        predicted_sinr=torch.ones((1, 1, 1)), alpha=0.1,
    )
    return FrozenTransmitPlan(
        report_tti=0, decision_tti=t, candidate_ues=(cell,), num_rbgs=18,
        subcarriers_per_rbg=1, serving_cell_index=cell, batch_index=0,
        tx_power_w=1., noise_power_w=.1, reported_interference_w=0.,
        num_rx_ant=1, num_tx_ant=1, bands=(band,),
    )


def _decision(active):
    allocation = torch.full((1, 18), -1, dtype=torch.long)
    if active:
        allocation[0, 0] = 0
    return DownlinkSchedulingDecision(CellAllocation(allocation), (0,), None)


def _network():
    cells = {}
    config = Phase4CohortConfig(injection_ttis=1, max_deadline_ttis=1, max_ack_delay_ttis=2)
    for cell in range(21):
        flow = 'research-class'
        packet = Phase4PacketWorld(
            num_ues=40, origin_cell_id=cell,
            flows=[QoSFlowSpec(0, flow, 1, 10, pdb_ttis=1)],
            feedback_delay_ttis=1, max_transmissions=2, seed=217+cell,
        )
        grants = NRGrantAssembler(
            bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(),
            channel_num_prbs=18, tbs_backend=lambda sizes: [2048 for _ in sizes],
        )
        def forbid_local_link(*_args):
            raise RuntimeError('Joint barrier is required')
        world = Phase4TrainingWorld(
            packet_world=packet, grants=grants,
            class_by_flow={(0, flow): cell % 3},
            link_provider=forbid_local_link, config=config,
            admitted_ues=(0,), require_radio_for_step=False,
        )
        cells[cell] = LocalCell(world, {0: cell}, object())
    return Phase4JointWorld(cells)


def _rollout(commit_order, monkeypatch):
    monkeypatch.setattr(cp, '_receive_sinr', _fake_sinr)
    monkeypatch.setattr(jw, 'finalize_causal_whole_grant_links', _fake_links)
    network = _network()
    arrival = {cell: (FlowPacketArrival(0, 'research-class', 16+cell),)
               for cell in range(21)}
    network.reset(initial_arrivals=arrival)
    h = torch.ones((1, 21, 1, 21, 1, 1, 18), dtype=torch.complex64)
    for cell in range(21):
        h[0, cell, 0, cell, 0, 0, :] = 2.
    journal = []
    for t in range(4):
        active = t == 0
        acts = {cell: _decision(active) for cell in range(21)}
        plans = {cell: _tx(cell, t) if active else SilentCell(cell, t)
                 for cell in range(21)}
        out = network.step(decisions=acts, transmissions=plans,
                           current_h_freq=h, commit_order=commit_order,
                           prefix_counts={cell: 8 for cell in range(21)})
        assert len(out.cells) == 21 and out.physical_tti == t
        assert out.terminated == (t == 3)
        if not out.terminated:
            assert all(state.tti_index == t+1 for state in out.next_public.values())
        journal.append(tuple((cell, out.cells[cell].reward,
                             out.cells[cell].scheduled.scheduled_tb_count)
                             for cell in range(21)))
    for cell in range(21):
        closed = network.cells[cell].world.closed
        assert closed is not None
        assert len(closed.costs) == 43
        assert closed.offered_bytes == 16+cell
        assert closed.timely_bytes == 16+cell
        assert closed.failed_bytes == 0
        assert closed.reward == pytest.approx((16+cell)*8/1e6)
        assert closed.offered_by_ue[0] == 16+cell
        assert closed.timely_by_ue[0] == 16+cell
        assert sum(closed.offered_by_ue[1:]) == 0
        assert sum(closed.offered_by_class) == 16+cell
        for i, c in enumerate(closed.costs[:40]):
            expected = ((.8*(16+cell)-(16+cell))*8/1e6) if i == 0 else 0.
            assert c == pytest.approx(expected, abs=1e-15)
        for cls in range(3):
            expected = -(0.05,0.10,0.20)[cls] * (16+cell)*8/1e6 if cls == cell%3 else 0.
            assert closed.costs[40+cls] == pytest.approx(expected, abs=1e-15)
    return journal


def test_21_active_cells_exact_ledger_order_and_seed_replay(monkeypatch):
    forward = _rollout(tuple(range(21)), monkeypatch)
    backward = _rollout(tuple(reversed(range(21))), monkeypatch)
    again = _rollout(tuple(range(21)), monkeypatch)
    assert forward == backward == again


def test_21_active_ue_sinr_and_muting_are_monotonic(monkeypatch):
    monkeypatch.setattr(cp, '_receive_sinr', _fake_sinr)
    h = torch.ones((1, 21, 1, 21, 1, 1, 18), dtype=torch.complex64)
    h[0, torch.arange(21), 0, torch.arange(21), 0, 0, :] = 2.
    plans = {cell: _tx(cell, 0) for cell in range(21)}
    active = cp.decode_coupled_frozen_plans(
        transmissions=plans, current_h_freq=h, physical_tti=0)
    expected = 4/(20+.1)
    assert len(active) == 21
    assert all(active[cell].band_sinrs[0].item() == pytest.approx(expected, rel=1e-5)
               for cell in range(21))
    muted = dict(plans)
    muted[20] = SilentCell(20, 0)
    quiet = cp.decode_coupled_frozen_plans(
        transmissions=muted, current_h_freq=h, physical_tti=0)
    assert quiet[0].band_sinrs[0].item() == pytest.approx(4/(19+.1), rel=1e-5)
    assert quiet[0].band_sinrs[0].item() > active[0].band_sinrs[0].item()


def test_no_future_reports_required_for_pre_action_public_state():
    from oran_scheduler.simulator.phase4_observation import Phase4TensorBuilder
    from oran_scheduler.simulator.phase4_objective import Phase4ObjectiveLedger
    packet = Phase4PacketWorld(
        num_ues=40, origin_cell_id=0,
        flows=[QoSFlowSpec(0, 'f', 1, 10, pdb_ttis=1)],
        feedback_delay_ttis=1)
    ledger = Phase4ObjectiveLedger(num_ues=40, class_by_flow={(0,'f'):0})
    packet.reset(seed=99)
    public = packet.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0,'f',8),))
    ledger.accept(tti_index=0, events=public.new_public_events,
                  offer_lookup={r.offer.packet_id:r.offer for r in packet.records()})
    tensors = Phase4TensorBuilder(num_ues=40, admitted_ues=(0,),
                injection_ttis=1, horizon_ttis=4, feedback_delay_ttis=1).build(
                    public=public, ledger=ledger, radio=None)
    assert not tensors.radio_complete
    with pytest.raises(RuntimeError, match='NOT a trainable actor input'):
        tensors.require_radio()
