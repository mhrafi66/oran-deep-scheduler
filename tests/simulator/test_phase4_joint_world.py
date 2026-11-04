"""Two local packet worlds, one shared-TTI coupled receive model.

Unit-test link adaptation is patched to a deterministic adapter. The Slurm
validation exercises the unpatched real-Sionna MCS/BLER implementation.
"""
import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.phase4_training_world import (
    Phase4TrainingWorld, Phase4CohortConfig,
)
from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_nr_grants import (
    NRBandwidthPart, PDSCHDataRegion, NRGrantAssembler, WholeGrantLink,
)
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
from oran_scheduler.simulator import phase4_joint_world as jw
from oran_scheduler.simulator import phase4_coupled_phy as cp

from test_phase4_coupled_phy import make_plan, channel


def make_joint():
    worlds = {}
    for cid in (0, 1):
        packet = Phase4PacketWorld(
            num_ues=40, origin_cell_id=cid,
            flows=[QoSFlowSpec(0, 'a', 1, 10, pdb_ttis=2)],
            feedback_delay_ttis=1, seed=19+cid,
        )
        grant = NRGrantAssembler(
            bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(),
            channel_num_prbs=18,
            tbs_backend=lambda shapes: [256 * 8 for _ in shapes],
        )
        def no_direct_link(*_args):
            raise RuntimeError('Local PHY cannot execute outside joint TTI')
        world = Phase4TrainingWorld(
            packet_world=packet, grants=grant,
            class_by_flow={(0, 'a'): 0}, link_provider=no_direct_link,
            config=Phase4CohortConfig(1, 2, 2),
            admitted_ues=[0], require_radio_for_step=False,
        )
        worlds[cid] = LocalCell(world, {0: cid}, object())
    return Phase4JointWorld(worlds)


def decision(enabled=True):
    a = torch.full((1, 18), -1, dtype=torch.long)
    if enabled:
        a[0, 0] = 0
    return DownlinkSchedulingDecision(CellAllocation(a), (0,), None)


@pytest.fixture(autouse=True)
def unit_test_phy(monkeypatch):
    # Analytical SINR with one stream/antenna. Independent covariance tests
    # validate the scheduled H W W^H H^H expression.
    def sinr(h, w, power, noise, covariance):
        projected = torch.einsum('sfirt,tl->sfirl', h, w)[..., 0, 0, 0]
        return ((power * projected.abs().square()) / (
            noise + covariance[..., 0, 0, 0].real)).unsqueeze(-1)
    monkeypatch.setattr(cp, '_receive_sinr', sinr)
    def fake_link(*, plan, outcome, config, forced_mcs_by_candidate):
        return {band.candidate_positions[0]: WholeGrantLink(
            band.candidate_positions[0], (band.rbg_index,),
            forced_mcs_by_candidate.get(band.candidate_positions[0], 0), 0.)
            for band in plan.bands}
    monkeypatch.setattr(jw, 'finalize_causal_whole_grant_links', fake_link)


def rollout(order):
    joint = make_joint()
    start = joint.reset(initial_arrivals={
        0: [FlowPacketArrival(0, 'a', 16)],
        1: [FlowPacketArrival(0, 'a', 24)],
    })
    assert set(start) == {0, 1} and all(v.tti_index == 0 for v in start.values())
    all_rew = {0:0., 1:0.}
    history = []
    while True:
        t = joint.states[0].tti_index
        assert joint.states[1].tti_index == t
        transmitting = t == 0
        acts = {cid: decision(transmitting) for cid in (0,1)}
        plans = {cid: make_plan(cid,cid,tti=t) if transmitting else SilentCell(cid,t)
                 for cid in (0,1)}
        transition = joint.step(
            decisions=acts, transmissions=plans,
            current_h_freq=channel(), prefix_counts={0:8,1:8},
            commit_order=order,
        )
        assert transition.physical_tti == t
        history.append((t, tuple(transition.cells[i].reward for i in (0,1)),
                        tuple(transition.cells[i].scheduled.scheduled_tb_count for i in (0,1))))
        for cid in (0, 1):
            all_rew[cid] += transition.cells[cid].reward
        if transition.terminated:
            break
    assert joint.cells[0].world.closed.offered_bytes == 16
    assert joint.cells[1].world.closed.offered_bytes == 24
    assert all_rew[0] == pytest.approx(16*8/1e6)
    assert all_rew[1] == pytest.approx(24*8/1e6)
    return history, all_rew


def test_two_local_schedulers_single_clock_and_order_invariant():
    forward = rollout([0,1])
    reversed_order = rollout([1,0])
    assert forward == reversed_order


def test_incomplete_joint_action_or_silent_label_rejected_before_any_step():
    joint = make_joint()
    joint.reset()
    h = channel()
    d = {0:decision(), 1:decision()}
    tx = {0:make_plan(0,0), 1:make_plan(1,1)}
    with pytest.raises(ValueError, match='All local schedulers'):
        joint.step(decisions={0:d[0]}, transmissions=tx, current_h_freq=h)
    assert all(w.world.state.tti_index == 0 for w in joint.cells.values())
    with pytest.raises(ValueError, match='cannot be marked silent'):
        joint.step(decisions=d, transmissions={0:tx[0],1:SilentCell(1,0)}, current_h_freq=h)
    assert all(w.world.state.tti_index == 0 for w in joint.cells.values())


def test_ue_mapping_and_wrong_frozen_allocation_fail_closed():
    joint = make_joint()
    joint.reset()
    d = {0:decision(), 1:decision()}
    tx = {0:make_plan(0,1), 1:make_plan(1,1)}
    with pytest.raises(ValueError, match='mapping differs'):
        joint.step(decisions=d, transmissions=tx, current_h_freq=channel())
    tx = {0:make_plan(0,0,rbg=1), 1:make_plan(1,1)}
    with pytest.raises(ValueError, match='not the sampled'):
        joint.step(decisions=d, transmissions=tx, current_h_freq=channel())


def test_direct_cell_out_of_band_advance_detected():
    joint = make_joint()
    joint.reset()
    # Calling the underlying local world directly must not be accepted as a
    # valid synchronized world transition (the link is intentionally guarded).
    with pytest.raises(RuntimeError, match='Local PHY'):
        joint.cells[0].world.step(decision=decision())
    assert joint.states[0].tti_index == 0


def test_same_physical_ue_served_from_two_cells_rejected():
    # Normally a local-to-global map is stable, but overlapping physical
    # ownership can arise during an incorrect handover remap.
    joint = make_joint()
    joint.cells[1].global_ue_by_local[0] = 0
    joint.reset()
    acts = {0: decision(), 1: decision()}
    txs = {0: make_plan(0, 0), 1: make_plan(1, 0)}
    with pytest.raises(ValueError, match='multiple cells'):
        joint.step(decisions=acts, transmissions=txs, current_h_freq=channel())
    assert joint.states[0].tti_index == 0


def test_band_physical_user_must_match_frozen_candidates():
    from dataclasses import replace
    joint = make_joint()
    joint.reset()
    p0 = make_plan(0,0)
    forged = replace(p0, bands=(replace(p0.bands[0], physical_ues=(1,)),))
    with pytest.raises(ValueError, match='identity mismatch'):
        joint.step(decisions={0:decision(),1:decision()},
                   transmissions={0:forged,1:make_plan(1,1)},
                   current_h_freq=channel())


def test_failed_partial_commit_poisoned_until_reset():
    joint = make_joint()
    joint.reset()
    acts = {0:decision(False),1:decision(False)}
    txs = {0:SilentCell(0,0),1:SilentCell(1,0)}
    # Arrivals beyond the injection boundary are prohibited. This exception
    # occurs during the second per-cell packet commit; the coordinator must
    # not report any partial joint transition or permit continued training.
    with pytest.raises(ValueError, match='arrivals are prohibited'):
        joint.step(decisions=acts, transmissions=txs,
                   current_h_freq=channel(),
                   next_arrivals={1:[FlowPacketArrival(0,'a',5)]})
    with pytest.raises(RuntimeError, match='poisoned'):
        _ = joint.states
    again = joint.reset()
    assert all(s.tti_index == 0 for s in again.values())
