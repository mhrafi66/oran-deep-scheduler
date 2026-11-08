"""Architecture R Slice 5C3: controlled real-PHY HARQ NACK -> retry -> ACK.

One active cell, one original 8-byte packet, other 20 cells silent.
The trusted channel fades severely at TTI 1 and recovers at TTI 2; the
transmitter has only the unchanged, explicitly stale TTI-0 SVD report.
We do not inject private feedback, TB errors, forced success, or fake links.
This is a synthetic radio stress/control, not a realistic temporal fading law.
"""
from __future__ import annotations

import gc
import json
import time

import torch


def main() -> None:
    device = 'cuda:0'
    if not torch.cuda.is_available():
        raise RuntimeError('An allocated CUDA GPU is required')
    torch.set_num_threads(4)
    torch.manual_seed(6115)
    torch.cuda.manual_seed_all(6115)

    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from sionna.phy.utils import dbm_to_watt
    from oran_scheduler.simulator.topology import TopologyConfig, generate_topology
    from oran_scheduler.simulator.channel import ChannelConfig, FrequencyChannelRuntime
    from oran_scheduler.phy.rank_diagnostic import compute_ideal_svd_rank_diagnostic
    from oran_scheduler.phy.csi import compute_ideal_svd_csi, extract_serving_mimo_rbg_channel
    from oran_scheduler.simulator.phase4_causal_phy import finalize_causal_whole_grant_links
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    from oran_scheduler.simulator.phase6_r_report_adapter import svd_report_to_radio
    from oran_scheduler.simulator.phase6_r_phy_bridge import bridge_r_action, shortlist_with_required_retries
    from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.phase4_coupled_phy import SilentCell, decode_coupled_frozen_plans
    from oran_scheduler.simulator.service_aware_nr_grants import NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.schedulers.allocation import CellAllocation

    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    with torch.no_grad():
        topo = generate_topology(TopologyConfig(
            batch_size=1, num_rings=1, num_ut_per_sector=1,
            seed=20261105, device=device,
        ))
        cfg = ChannelConfig(
            carrier_frequency_hz=4e9, subcarrier_spacing_hz=30e3,
            num_rbs=18, subcarriers_per_rb=12, num_ofdm_symbols=1,
            antenna_mode='paper', device=device, seed=20261106,
        )
        H_report = FrequencyChannelRuntime(config=cfg).generate(
            topology=topo, seed=20261106, batch_size=1,
        ).h_freq
        assert tuple(H_report.shape) == (1, 21, 4, 21, 192, 1, 216)
        serving = torch.arange(21, dtype=torch.long, device=device)[None]
        power_t = dbm_to_watt(44., precision=cfg.precision, device=device) / cfg.num_subcarriers
        noise_t = torch.as_tensor(
            BOLTZMANN_CONSTANT * 294. * cfg.subcarrier_spacing_hz,
            dtype=torch.float32, device=device,
        )
        diag = compute_ideal_svd_rank_diagnostic(
            h_freq=H_report, serving_bs=serving, num_rbgs=18,
            tx_power_per_subcarrier_w=power_t,
            noise_power_per_subcarrier_w=noise_t,
        )
        extracted = extract_serving_mimo_rbg_channel(
            h_freq=H_report, serving_bs=serving, num_rbgs=18,
        )
        report = compute_ideal_svd_csi(
            h_serving_rbg=extracted.h_serving_rbg,
            rank1_rbg_score=diag.rank1_rbg_spectral_efficiency,
            rank2_rbg_score=diag.rank2_rbg_spectral_efficiency,
        )
        power = float(power_t.detach().cpu())
        noise = float(noise_t.detach().cpu())
        assert report.recommended_rank.device.type == 'cuda'

        # TTI 0 is a public-state warmup: no action, no hidden-channel-informed report.
        # The TTI-0 report is published only to the TTI-1 observation provider.
        clock = Phase4CohortConfig(injection_ttis=3, max_deadline_ttis=4,
                                    max_ack_delay_ttis=2)
        la = LinkAdaptationConfig(device=device)
        cells = {}
        for cell in range(21):
            packet = Phase4PacketWorld(
                num_ues=40, origin_cell_id=cell,
                flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=4)],
                feedback_delay_ttis=1, max_transmissions=2,
                seed=20261107 + cell,
            )
            grants = NRGrantAssembler(
                bandwidth=NRBandwidthPart(18, 1),
                region=PDSCHDataRegion(), channel_num_prbs=18,
            )
            def no_direct_link(*_args):
                raise RuntimeError('Only the synchronized physical barrier may decode')
            if cell in (0,):
                def provider(public, physical_cell=cell):
                    t = public.tti_index
                    if t not in (1, 2):
                        return None
                    # Intentionally stale TTI-0 report; no future/current H
                    # enters any actor observation even after the fade.
                    return svd_report_to_radio(
                        report=report,
                        local_to_global={0: physical_cell},
                        admitted_ues=(0,), report_tti=0, decision_tti=t,
                        power_per_subcarrier_w=power,
                        noise_per_subcarrier_w=noise,
                    )
            else:
                provider = None
            world = Phase4TrainingWorld(
                packet_world=packet, grants=grants,
                class_by_flow={(0, 'critical'): cell % 3},
                link_provider=no_direct_link, radio_provider=provider,
                admitted_ues=(0,), config=clock,
                require_radio_for_step=False,  # TTI 0 / drain deliberately silent
            )
            cells[cell] = LocalCell(world, {0: cell}, la)
        network = Phase4JointWorld(cells)
        network.reset(initial_arrivals={
            0: [FlowPacketArrival(0, 'critical', 8)],
        })

        def silence(t: int):
            decision = DownlinkSchedulingDecision(
                CellAllocation(torch.full((8, 18), -1,
                    dtype=torch.long, device=device)), (0,), None,
            )
            return ({cid: decision for cid in range(21)},
                    {cid: SilentCell(cid, t) for cid in range(21)})

        d0, t0 = silence(0)
        warm = network.step(decisions=d0, transmissions=t0,
                            current_h_freq=H_report)
        assert warm.physical_tti == 0 and not warm.terminated
        print('R_SLICE5C3_CAUSAL_WARMUP_TTI0_PASS', flush=True)
        actor = RRelationalActor().to(device).eval()
        # The first *true* channel is severely faded; the transmitter keeps
        # the immutable published TTI-0 report and is not told this fade.
        h_bad = H_report * 1.0e-4
        h_good = H_report
        del diag, extracted
        rewards = {cid: warm.cells[cid].reward for cid in range(21)}
        actions_taken = []
        original_reservation = None

        for t, actual_h in ((1, h_bad), (2, h_good)):
            state = network.states[0]
            assert state.tti_index == t
            assert state.tensors.report_tti == 0
            assert state.tensors.radio_complete
            state.require_training_ready()

            if t == 1:
                assert state.retry_reservations == ()
                assert state.packets.harq == ()
            else:
                assert state.packets.nack_ues == (0,), (
                    'Real PHY failure did not produce a public NACK'
                )
                assert len(state.packets.harq) == 1
                assert state.packets.harq[0].state == 'retransmit'
                assert len(state.retry_reservations) == 1
                original_reservation = state.retry_reservations[0]
                assert original_reservation.ue_index == 0
                for rbg in original_reservation.rbgs:
                    assert float(state.tensors.rbg[rbg, 2]) == 0.
                    assert float(state.tensors.edge[0, rbg, 7]) == 0.
                print('R_SLICE5C3_PUBLIC_NACK_AND_RESERVATION_PASS',
                      {'tti': t, 'nack_ues': list(state.packets.nack_ues),
                       'rbgs': list(original_reservation.rbgs),
                       'mcs': original_reservation.mcs_index,
                       'layers': original_reservation.num_layers}, flush=True)

            candidates = shortlist_with_required_retries(state, (0,))
            assert 0 in candidates
            obs = from_phase4(state.tensors, candidates).to(device)
            trace = actor(obs, greedy=False)
            assert torch.isfinite(trace.logp).item()
            if t == 2:
                # The learner must not sample the RBGs committed to HARQ.
                raw = trace.allocation.candidate_by_user_slot
                for rbg in original_reservation.rbgs:
                    assert not bool((raw[:, rbg] >= 0).any()), (
                        'Actor sampled an RBG that belongs to a forced retry'
                    )
            bridged = bridge_r_action(
                state=state, observation=obs, trace=trace,
                reported_csi=report, local_to_global={0: 0},
                serving_cell_index=0, tx_power_w=power,
                noise_power_w=noise, subcarriers_per_rbg=12,
            )
            assert bridged.transmission.decision_tti == t
            assert bridged.transmission.report_tti == 0
            assert torch.equal(trace.actions - 1,
                               trace.allocation.candidate_by_user_slot)
            assert len(bridged.transmission.bands) >= 1
            if t == 2:
                assert 0 in bridged.retried_local_ues
                retry_rbgs = tuple(b.rbg_index for b in bridged.transmission.bands)
                assert retry_rbgs == original_reservation.rbgs, (
                    'Frozen HARQ RBG grant changed during retry'
                )
                assert all(b.layer_ue_position.numel() == original_reservation.num_layers
                           for b in bridged.transmission.bands)
                print('R_SLICE5C3_ACTOR_RETRY_RESERVATION_PASS', flush=True)

            decisions, transmissions = silence(t)
            decisions[0] = bridged.decision
            transmissions[0] = bridged.transmission
            # Diagnostic only: decode actual H *after* the actor is frozen.
            true_grants = decode_coupled_frozen_plans(
                transmissions=transmissions, current_h_freq=actual_h,
                physical_tti=t,
            )
            forced = ({bridged.decision.queue_ue_by_candidate.index(0):
                       original_reservation.mcs_index}
                      if original_reservation is not None else None)
            links = finalize_causal_whole_grant_links(
                plan=bridged.transmission, outcome=true_grants[0],
                config=la, forced_mcs_by_candidate=forced,
            )
            sized = cells[0].world.grants.size(cells[0].world.grants.plan(
                allocation=bridged.decision.allocation,
                queue_ue_by_candidate=bridged.decision.queue_ue_by_candidate,
                whole_links=links,
            ))
            assert len(sized) == 1
            grant = sized[0]
            assert grant.payload_capacity_bytes >= 8
            if t == 1:
                assert grant.plan.tbler >= 0.99, (
                    'Controlled fade did not cause a near-certain PHY failure'
                )
            else:
                assert grant.plan.mcs_index == original_reservation.mcs_index
                assert grant.plan.assigned_rbgs == original_reservation.rbgs
                assert grant.plan.num_layers == original_reservation.num_layers
                assert grant.payload_capacity_bytes == original_reservation.payload_capacity_bytes
                assert grant.plan.tbler < 0.38, (
                    'Recovered physical link is not reliable enough for the fixed RNG draw'
                )
            detail = {
                'tti': t, 'report_tti': 0,
                'current_channel': 'faded_1e-4' if t == 1 else 'recovered',
                'actor_logp': float(trace.logp.detach().cpu()),
                'physical_tbler': grant.plan.tbler,
                'mcs': grant.plan.mcs_index,
                'payload_capacity_bytes': grant.payload_capacity_bytes,
                'rbgs': list(grant.plan.assigned_rbgs),
                'public_nack_ues': list(state.packets.nack_ues),
                'retried_local_ues': list(bridged.retried_local_ues),
            }
            print('R_SLICE5C3_REAL_PHY_DIAGNOSTIC',
                  json.dumps(detail, sort_keys=True), flush=True)

            tr = network.step(
                decisions=decisions, transmissions=transmissions,
                current_h_freq=actual_h, prefix_counts={0: 8},
            )
            assert tr.physical_tti == t and not tr.terminated
            assert len(tr.cells[0].costs) == 43
            assert tr.cells[0].scheduled.scheduled_tb_count == 1
            assert all(tr.cells[c].scheduled.scheduled_tb_count == 0
                       for c in range(1, 21))
            for cid in range(21):
                rewards[cid] += tr.cells[cid].reward
            actions_taken.append(t)
            if t == 1:
                assert network.states[0].packets.nack_ues == (0,)
                assert len(network.states[0].retry_reservations) == 1
            else:
                assert network.states[0].packets.harq == ()
                assert any(e.kind == 'timely_completed'
                           for e in network.states[0].packets.new_public_events)
                print('R_SLICE5C3_RETRY_ACK_TIMELY_PASS', flush=True)
        assert actions_taken == [1, 2]

        for t in range(3, clock.total_ttis):
            decisions, transmissions = silence(t)
            tr = network.step(decisions=decisions, transmissions=transmissions,
                              current_h_freq=h_good)
            assert tr.physical_tti == t
            for cid in range(21):
                rewards[cid] += tr.cells[cid].reward
        assert tr.terminated
        totals = cells[0].world.packet_world.totals()
        print('R_SLICE5C3_PACKET_TOTALS',
              json.dumps(totals, sort_keys=True), flush=True)
        print('R_SLICE5C3_PACKET_EVENTS',
              [e.kind for e in cells[0].world.packet_world.events()],
              flush=True)
        assert totals['offered_original_bytes'] == 8
        assert totals['timely_original_bytes'] == 8
        assert totals['failed_original_bytes'] == 0
        assert totals['unresolved_original_bytes'] == 0
        assert totals['pending_harq'] == 0
        assert totals['attempts'] == 2
        assert totals['acks'] == 1
        assert totals['nacks'] == 1
        assert totals['acknowledged_unique_bytes'] == 8
        for cid in range(21):
            closed = cells[cid].world.closed
            assert closed is not None and len(closed.costs) == 43
            if cid == 0:
                assert closed.offered_bytes == 8
                assert closed.timely_bytes == 8 and closed.failed_bytes == 0
            else:
                assert closed.offered_bytes == 0
            assert abs(rewards[cid] - closed.reward) < 1e-9
        print('R_SLICE5C3_HARQ_LEDGER_RECONCILED_PASS', flush=True)

    torch.cuda.synchronize(0)
    print('R_SLICE5C3_METRICS', json.dumps({
        'device': device, 'active_R_cells': 1,
        'declared_cells': 21, 'actor_action_ttis': 2,
        'total_physical_ttis_including_drain': clock.total_ttis,
        'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
        'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(0),
        'elapsed_seconds': round(time.perf_counter()-start,3),
        'untrained_actor': True, 'ppo_updates': 0,
        'report_ttis': [0, 0], 'action_and_decode_ttis': [1, 2],
    }, sort_keys=True), flush=True)
    print('R_SLICE5C3_HARQ_GPU_ACCEPTANCE_PASS', flush=True)

if __name__ == '__main__':
    main()
