"""Round 6 GPU gate: 21 *simultaneously active* local packet schedulers.

One generated real-Sionna reduced-band physical frame, 21 independent
per-cell transmit plans, coupled post-precoder SINR, NR grant sizing, packet
ACK and closed cohort. One physical frame reused for the short drain period:
this certifies a causal shared-world integration, NOT a temporal-fading study.
No trained neural actor, calibrated PHY or production 273-PRB workload.
"""
from __future__ import annotations

import argparse
import time

import torch


def run(device: str):
    if device != 'cuda:0' or not torch.cuda.is_available():
        raise RuntimeError('Real Sionna certification requires allocated cuda:0')
    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from sionna.phy.utils import dbm_to_watt
    from oran_scheduler.simulator.topology import TopologyConfig, generate_topology
    from oran_scheduler.simulator.channel import ChannelConfig, FrequencyChannelRuntime
    from oran_scheduler.phy.rank_diagnostic import compute_ideal_svd_rank_diagnostic
    from oran_scheduler.phy.csi import compute_ideal_svd_csi, extract_serving_mimo_rbg_channel
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
    from oran_scheduler.simulator.phase4_coupled_phy import decode_coupled_frozen_plans, SilentCell
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.phase4_experiment_provenance import Phase4SeedPlan, estimate_channel_bytes, assert_microbatch_fits
    from oran_scheduler.simulator.service_aware_nr_grants import NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.schedulers.allocation import CellAllocation

    seed = Phase4SeedPlan(20261103, 'phase5-round6-21-active-v1')
    clock = Phase4CohortConfig(injection_ttis=1, max_deadline_ttis=1, max_ack_delay_ttis=2)
    torch.cuda.reset_peak_memory_stats(0)
    free, total = torch.cuda.mem_get_info(0)
    raw = estimate_channel_bytes(batch=1, users=21, rx_ports=4, cells=21,
                                 tx_ports=192, ofdm_symbols=1, subcarriers=216)
    assert_microbatch_fits(estimated_channel_bytes=raw, available_gpu_bytes=free,
                           max_fraction=.25)
    print('ROUND6_21_ACTIVE_CHANNEL_RAW_BYTES', raw)
    start = time.perf_counter()
    with torch.no_grad():
        topology = generate_topology(TopologyConfig(
            batch_size=1, num_rings=1, num_ut_per_sector=1,
            seed=seed.seed(stream='topology') % (2**31), device=device,
        ))
        chan = ChannelConfig(
            carrier_frequency_hz=4e9, subcarrier_spacing_hz=30e3,
            num_rbs=18, subcarriers_per_rb=12, num_ofdm_symbols=1,
            antenna_mode='paper', device=device,
            seed=seed.seed(stream='channel') % (2**31),
        )
        H = FrequencyChannelRuntime(config=chan).generate(
            topology=topology, seed=chan.seed, batch_size=1,
        ).h_freq
        assert tuple(H.shape[:5]) == (1, 21, 4, 21, 192)
        assert H.shape[-1] == 216 and H.shape[-2] == 1
        print('ROUND6_21_ACTIVE_SIONNA_H_SHAPE', tuple(H.shape))
        serving = torch.arange(21, dtype=torch.long, device=device)[None]
        pwr = dbm_to_watt(44., precision=chan.precision, device=device) / chan.num_subcarriers
        noise = torch.as_tensor(BOLTZMANN_CONSTANT * 294. * chan.subcarrier_spacing_hz,
                                dtype=torch.float32, device=device)
        rank = compute_ideal_svd_rank_diagnostic(
            h_freq=H, serving_bs=serving, num_rbgs=18,
            tx_power_per_subcarrier_w=pwr,
            noise_power_per_subcarrier_w=noise,
        )
        extract = extract_serving_mimo_rbg_channel(
            h_freq=H, serving_bs=serving, num_rbgs=18,
        )
        report = compute_ideal_svd_csi(
            h_serving_rbg=extract.h_serving_rbg,
            rank1_rbg_score=rank.rank1_rbg_spectral_efficiency,
            rank2_rbg_score=rank.rank2_rbg_spectral_efficiency,
        )
        power = float(pwr.detach().cpu())
        n = float(noise.detach().cpu())
        la = LinkAdaptationConfig(device=device)

        def new_network():
            cells = {}
            for cell in range(21):
                packet = Phase4PacketWorld(
                    num_ues=40, origin_cell_id=cell,
                    flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=1)],
                    feedback_delay_ttis=1, max_transmissions=2,
                    seed=seed.seed(stream='decode', identity=cell) % (2**31),
                )
                grant = NRGrantAssembler(
                    bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(),
                    channel_num_prbs=18,
                )
                def deny_individual(*_args):
                    raise RuntimeError('Bypass of coupled PHY barrier')
                world = Phase4TrainingWorld(
                    packet_world=packet, grants=grant,
                    class_by_flow={(0, 'critical'): cell % 3},
                    link_provider=deny_individual, radio_provider=None,
                    admitted_ues=(0,), config=clock, require_radio_for_step=False,
                )
                cells[cell] = LocalCell(world, {0: cell}, la)
            return Phase4JointWorld(cells)

        decisions = {}
        transmit = {}
        for cell in range(21):
            alloc = torch.full((1, 18), -1, dtype=torch.long, device=device)
            alloc[0, 0] = 0
            decisions[cell] = DownlinkSchedulingDecision(CellAllocation(alloc), (0,), None)
            transmit[cell] = freeze_transmitter_from_report(
                allocation=decisions[cell].allocation,
                candidate_ues=torch.tensor([cell], dtype=torch.long, device=device),
                reported_csi=report, report_tti=0, decision_tti=0,
                subcarriers_per_rbg=12, serving_cell_index=cell,
                tx_power_w=power, noise_power_w=n,
                tti_duration_s=clock.tti_duration_s,
            )
        assert len(transmit) == 21 and all(len(v.bands) == 1 for v in transmit.values())
        physical = decode_coupled_frozen_plans(
            transmissions=transmit, current_h_freq=H, physical_tti=0,
        )
        reversed_physical = decode_coupled_frozen_plans(
            transmissions=dict(reversed(list(transmit.items()))),
            current_h_freq=H, physical_tti=0,
        )
        assert all(torch.equal(physical[i].band_sinrs[0], reversed_physical[i].band_sinrs[0])
                   for i in range(21))
        # Select the strongest *actual* interferer at victim UE 0.
        # Muting a far-away BS can be numerically indistinguishable at float32
        # even though its covariance contribution is nonzero.
        interference_strength = {}
        for neighbor in range(1, 21):
            beam = transmit[neighbor].bands[0].precoder
            victim_h = H[0, 0, :, neighbor, :, 0, :12].permute(2, 0, 1)
            projected = torch.einsum('frt,tl->frl', victim_h, beam)
            interference_strength[neighbor] = float(
                (projected.abs().square().sum() *
                 (transmit[neighbor].tx_power_w / beam.shape[1])).detach().cpu()
            )
        strongest = max(interference_strength, key=interference_strength.get)
        assert interference_strength[strongest] > 0.0
        muted = dict(transmit)
        muted[strongest] = SilentCell(strongest, 0)
        silent_physical = decode_coupled_frozen_plans(
            transmissions=muted, current_h_freq=H, physical_tti=0,
        )
        assert torch.all(silent_physical[0].band_sinrs[0] >= physical[0].band_sinrs[0] - 1e-7)
        assert torch.any(silent_physical[0].band_sinrs[0] > physical[0].band_sinrs[0])
        print('ROUND6_MUTED_STRONGEST_INTERFERER', strongest)
        print('ROUND6_21_ACTIVE_REAL_SIONNA_COUPLING_PASS')

        def episode(order):
            network = new_network()
            network.reset(initial_arrivals={cell: [FlowPacketArrival(0,'critical',8)]
                                            for cell in range(21)})
            log = []
            for t in range(clock.total_ttis):
                if t == 0:
                    plan = transmit
                    acts = decisions
                else:
                    plan = {cell: SilentCell(cell, t) for cell in range(21)}
                    acts = {
                        cell: DownlinkSchedulingDecision(
                            CellAllocation(torch.full((1,18), -1, dtype=torch.long,
                                                      device=device)), (0,), None,
                        ) for cell in range(21)
                    }
                result = network.step(
                    decisions=acts, transmissions=plan, current_h_freq=H,
                    commit_order=order, prefix_counts={cell:8 for cell in range(21)},
                )
                assert result.physical_tti == t and len(result.cells) == 21
                assert result.terminated == (t == clock.total_ttis-1)
                log.append(tuple((result.cells[cell].reward,
                                  result.cells[cell].scheduled.scheduled_tb_count,
                                  result.cells[cell].costs)
                                 for cell in range(21)))
            for cell in range(21):
                cohort = network.cells[cell].world.closed
                assert cohort is not None and len(cohort.costs) == 43
                assert cohort.offered_bytes == 8
                assert cohort.offered_bytes == cohort.timely_bytes + cohort.failed_bytes
                assert sum(cohort.offered_by_class) == 8
                assert cohort.original_packet_count == 1
                assert abs(sum(row[cell][0] for row in log)-cohort.reward)<1e-12
            return log

        a = episode(tuple(range(21)))
        b = episode(tuple(reversed(range(21))))
        assert a == b
        print('ROUND6_21_ACTIVE_REAL_SIONNA_ORDER_REPLAY_PASS')
        print('ROUND6_21_ACTIVE_43_COST_AND_PACKET_RECONCILIATION_PASS')
    torch.cuda.synchronize(0)
    elapsed = time.perf_counter()-start
    print('ROUND6_21_ACTIVE_ELAPSED_SECONDS', round(elapsed, 3))
    print('ROUND6_21_ACTIVE_PEAK_GPU_ALLOCATED_BYTES', torch.cuda.max_memory_allocated(0))
    print('ROUND6_21_ACTIVE_PEAK_GPU_RESERVED_BYTES', torch.cuda.max_memory_reserved(0))
    print('ROUND6_REAL_SIONNA_21_ACTIVE_PASS')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    run(args.device)


if __name__=='__main__':
    main()
