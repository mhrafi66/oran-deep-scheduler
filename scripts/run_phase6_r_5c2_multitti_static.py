"""Architecture R Slice 5C2: three consecutive real-Sionna actor TTIs.

One active cell; 20 silent cells; three 8-byte offers (TTIs 0, 2, 3).
Stationary H, reports published at t-1, real ACK/HARQ and packet closure.
This validates sequencing, not policy quality or temporal channel realism.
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
        clock = Phase4CohortConfig(injection_ttis=4, max_deadline_ttis=4,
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
                    if t not in (1, 2, 3):
                        return None
                    # Stationary H is unchanged. Only after TTI t-1 completes
                    # does the public report for decision TTI t become visible.
                    return svd_report_to_radio(
                        report=report,
                        local_to_global={0: physical_cell},
                        admitted_ues=(0,), report_tti=t-1, decision_tti=t,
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
        print('R_SLICE5C2_CAUSAL_WARMUP_TTI0_PASS', flush=True)
        actor = RRelationalActor().to(device).eval()
        H_current = H_report  # Static PHY control; never passed to the actor.
        del diag, extracted
        assert tuple(H_current.shape) == (1, 21, 4, 21, 192, 1, 216)
        rewards = {cid: warm.cells[cid].reward for cid in range(21)}
        actions_taken = []
        for t in (1, 2, 3):
            state = network.states[0]
            assert state.tti_index == t
            assert state.tensors.report_tti == t - 1
            assert state.tensors.radio_complete
            state.require_training_ready()
            candidates = shortlist_with_required_retries(state, (0,))
            obs = from_phase4(state.tensors, candidates).to(device)
            trace = actor(obs, greedy=False)
            assert torch.isfinite(trace.logp).item()
            bridged = bridge_r_action(
                state=state, observation=obs, trace=trace,
                reported_csi=report, local_to_global={0: 0},
                serving_cell_index=0, tx_power_w=power,
                noise_power_w=noise, subcarriers_per_rbg=12,
            )
            assert bridged.transmission.decision_tti == t
            assert bridged.transmission.report_tti == t - 1
            assert torch.equal(trace.actions - 1,
                               trace.allocation.candidate_by_user_slot)
            assert len(bridged.transmission.bands) >= 1
            decisions, transmissions = silence(t)
            decisions[0] = bridged.decision
            transmissions[0] = bridged.transmission
            # The single synchronized barrier uses hidden H only AFTER freeze.
            # Inject an 8-byte packet for TTI 2 and TTI 3, respectively.
            incoming = ({0: (FlowPacketArrival(0, 'critical', 8),)}
                        if t in (1, 2) else None)
            tr = network.step(
                decisions=decisions, transmissions=transmissions,
                current_h_freq=H_current, next_arrivals=incoming,
                prefix_counts={0: 8},
            )
            assert tr.physical_tti == t and not tr.terminated
            assert len(tr.cells[0].costs) == 43
            assert tr.cells[0].scheduled.scheduled_tb_count == 1
            assert all(tr.cells[c].scheduled.scheduled_tb_count == 0
                       for c in range(1, 21))
            for cid in range(21):
                rewards[cid] += tr.cells[cid].reward
            detail = {
                'tti': t, 'report_tti': t - 1,
                'rbgs': len(bridged.transmission.bands),
                'prefix_count': tr.cells[0].prefix_count,
                'harq_public': len(state.packets.harq),
                'reserved_retries': len(state.retry_reservations),
                'new_nack_ues': list(state.packets.nack_ues),
                'logp': float(trace.logp.detach().cpu()),
                'reward': tr.cells[0].reward,
            }
            actions_taken.append(detail)
            print('R_SLICE5C2_ACTION_TTI_PASS',
                  json.dumps(detail, sort_keys=True), flush=True)
        assert [x['tti'] for x in actions_taken] == [1, 2, 3]
        assert [x['report_tti'] for x in actions_taken] == [0, 1, 2]
        print('R_SLICE5C2_THREE_ACTOR_TTIS_PASS', flush=True)

        for t in range(4, clock.total_ttis):
            decisions, transmissions = silence(t)
            tr = network.step(decisions=decisions, transmissions=transmissions,
                              current_h_freq=H_current)
            assert tr.physical_tti == t
            for cid in range(21):
                rewards[cid] += tr.cells[cid].reward
        assert tr.terminated
        totals = cells[0].world.packet_world.totals()
        print('R_SLICE5C2_PACKET_TOTALS',
              json.dumps(totals, sort_keys=True), flush=True)
        print('R_SLICE5C2_PACKET_EVENTS',
              [e.kind for e in cells[0].world.packet_world.events()],
              flush=True)
        assert totals['offered_original_bytes'] == 24
        assert totals['unresolved_original_bytes'] == 0
        assert totals['pending_harq'] == 0
        assert totals['timely_original_bytes'] + totals['failed_original_bytes'] == 24
        assert totals['acks'] >= 1
        assert sum(e.kind == 'offered'
                   for e in cells[0].world.packet_world.events()) == 3
        for c in range(21):
            closed = cells[c].world.closed
            assert closed is not None and len(closed.costs) == 43
            if c in (0,):
                assert closed.offered_bytes == 24
                assert closed.timely_bytes + closed.failed_bytes == 24
            else:
                assert closed.offered_bytes == 0
            assert abs(rewards[c] - closed.reward) < 1e-9
        print('R_SLICE5C2_MULTITTI_LEDGER_RECONCILED_PASS',
              {c: {'timely_bytes': cells[c].world.closed.timely_bytes,
                   'failed_bytes': cells[c].world.closed.failed_bytes}
               for c in (0,)}, flush=True)

    torch.cuda.synchronize(0)
    print('R_SLICE5C2_METRICS', json.dumps({
        'device':device, 'active_R_cells':1,
        'declared_cells':21, 'actor_action_ttis':3,
        'total_physical_ttis_including_drain':clock.total_ttis,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
        'elapsed_seconds':round(time.perf_counter()-start,3),
        'untrained_actor':True, 'ppo_updates':0,
        'report_ttis':[0,1,2],'action_and_decode_ttis':[1,2,3],
    }, sort_keys=True), flush=True)
    print('R_SLICE5C2_MULTITTI_GPU_ACCEPTANCE_PASS',flush=True)

if __name__ == '__main__':
    main()
