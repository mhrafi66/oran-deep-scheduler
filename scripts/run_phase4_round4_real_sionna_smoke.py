"""Round 4 GPU gate: generated-Sionna 21-BS world, 21 LOCAL packet schedulers.

Only two local cells deliberately transmit while the others explicitly mute.
This is a coupled-PHY + common-clock integration diagnostic, NOT 21 trained
actors, full bandwidth, field-calibrated BLER, or a deployment benchmark.
"""
from __future__ import annotations

import argparse
import torch


def run(device: str):
    if not device.startswith('cuda:') or not torch.cuda.is_available():
        raise RuntimeError('This generated-Sionna smoke requires allocated GPU cuda:0')
    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from sionna.phy.utils import dbm_to_watt
    from oran_scheduler.simulator.channel import ChannelConfig
    from oran_scheduler.simulator.topology import TopologyConfig, generate_topology, subset_topology_ues
    from oran_scheduler.simulator.temporal_channel import VelocityWindowFrequencyChannelRuntime
    from oran_scheduler.simulator.service_aware_temporal_csi import TemporalWindowFrameSource
    from oran_scheduler.phy.rank_diagnostic import compute_ideal_svd_rank_diagnostic
    from oran_scheduler.phy.csi import compute_ideal_svd_csi, extract_serving_mimo_rbg_channel
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    from oran_scheduler.schedulers.allocation import CellAllocation
    from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
    from oran_scheduler.simulator.phase4_coupled_phy import (
        SilentCell, decode_coupled_frozen_plans, scheduled_interference_covariance,
    )
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.service_aware_nr_grants import (
        NRBandwidthPart, PDSCHDataRegion, NRGrantAssembler,
    )
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision

    cfg = Phase4CohortConfig(1, 2, 2)
    with torch.no_grad():
        topology = generate_topology(TopologyConfig(
            batch_size=1, num_rings=1, num_ut_per_sector=1, seed=321, device=device,
        ))
        topology = subset_topology_ues(
            topology=topology,
            global_ue_indices=torch.tensor([0, 1], dtype=torch.long, device=device),
        )
        chan = ChannelConfig(
            carrier_frequency_hz=4e9, subcarrier_spacing_hz=30e3,
            num_rbs=18, subcarriers_per_rb=12, num_ofdm_symbols=1,
            antenna_mode='paper', device=device, seed=141,
        )
        window = VelocityWindowFrequencyChannelRuntime(config=chan).generate_window(
            topology=topology, seed=987, batch_size=1,
            num_ttis=cfg.total_ttis, tti_duration_s=cfg.tti_duration_s,
        )
        frames = TemporalWindowFrameSource(window)
        first = frames(0)
        assert first.shape[3] == 21 and first.shape[1] == 2
        # We explicitly choose two physical serving cells for the interference
        # diagnostic. No claim of optimal association/per-cell UE placement.
        serving = torch.tensor([[0, 1]], dtype=torch.long, device=device)
        power = dbm_to_watt(44., precision=chan.precision, device=device) / chan.num_subcarriers
        noise = torch.as_tensor(
            BOLTZMANN_CONSTANT * 294. * chan.subcarrier_spacing_hz,
            dtype=torch.float32, device=device,
        )
        rank = compute_ideal_svd_rank_diagnostic(
            h_freq=first, serving_bs=serving, num_rbgs=18,
            tx_power_per_subcarrier_w=power,
            noise_power_per_subcarrier_w=noise,
        )
        extracted = extract_serving_mimo_rbg_channel(
            h_freq=first, serving_bs=serving, num_rbgs=18,
        )
        report = compute_ideal_svd_csi(
            h_serving_rbg=extracted.h_serving_rbg,
            rank1_rbg_score=rank.rank1_rbg_spectral_efficiency,
            rank2_rbg_score=rank.rank2_rbg_spectral_efficiency,
        )
        p = float(power.detach().cpu().item())
        n = float(noise.detach().cpu().item())
        la = LinkAdaptationConfig(device=device)
        local = {}
        for cell in range(21):
            packet = Phase4PacketWorld(
                num_ues=40, origin_cell_id=cell,
                flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=2)],
                feedback_delay_ttis=1, max_transmissions=3, seed=100+cell,
            )
            grants = NRGrantAssembler(
                bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(),
                channel_num_prbs=18,
            )
            def no_direct_link(*_args):
                raise RuntimeError('Cell must be executed through the joint barrier')
            world = Phase4TrainingWorld(
                packet_world=packet, grants=grants,
                class_by_flow={(0, 'critical'): 0},
                link_provider=no_direct_link, radio_provider=None,
                admitted_ues=[0], config=cfg, require_radio_for_step=False,
            )
            local[cell] = LocalCell(world, {0:cell} if cell < 2 else {}, la)
        network = Phase4JointWorld(local)
        network.reset(initial_arrivals={
            0:[FlowPacketArrival(0,'critical',12)],
            1:[FlowPacketArrival(0,'critical',12)],
        })
        total = [0.] * 21
        for t in range(cfg.total_ttis):
            # 21 independent local decision records; every other cell explicit
            # empty instead of an implicit always-loaded isotropic interferer.
            decisions = {}
            transmissions = {}
            for cell in range(21):
                send = t == 0 and cell in (0, 1)
                allocation = torch.full((1,18), -1, dtype=torch.long, device=device)
                if send:
                    allocation[0,0:2] = 0
                decisions[cell] = DownlinkSchedulingDecision(
                    CellAllocation(allocation), (0,) if cell < 2 else (), None,
                )
                if send:
                    transmissions[cell] = freeze_transmitter_from_report(
                        allocation=decisions[cell].allocation,
                        candidate_ues=torch.tensor([cell], dtype=torch.long, device=device),
                        reported_csi=report, report_tti=0, decision_tti=t,
                        subcarriers_per_rbg=12, serving_cell_index=cell,
                        tx_power_w=p, noise_power_w=n,
                        tti_duration_s=cfg.tti_duration_s,
                    )
                else:
                    transmissions[cell] = SilentCell(cell, t)
            current = frames(t)
            if t == 0:
                coupled = decode_coupled_frozen_plans(
                    transmissions=transmissions, current_h_freq=current,
                    physical_tti=t,
                )
                mute = dict(transmissions)
                mute[1] = SilentCell(1, 0)
                no_neighbor = decode_coupled_frozen_plans(
                    transmissions=mute, current_h_freq=current,
                    physical_tti=t,
                )
                victim = coupled[0].band_sinrs[0]
                without = no_neighbor[0].band_sinrs[0]
                assert torch.all(without >= victim - 1e-7), 'Muting increased interference unexpectedly'
                # The cross-channel covariance must be strictly nonzero for
                # a transmitting neighbor with a nonzero generated channel.
                band = transmissions[0].bands[0]
                all_bs = current[
                    0, list(band.physical_ues), :, :, :, :, 0:12
                ].permute(0, 4, 5, 2, 1, 3).contiguous()
                cov = scheduled_interference_covariance(
                    all_bs_channel=all_bs, serving_cell_index=0,
                    rbg_index=0, transmissions=transmissions,
                )
                assert float(cov.abs().max()) > 0., 'Generated neighbor channel vanished'
                print('PHASE4_ROUND4_REAL_SIONNA_NEIGHBOR_MUTE_PASS')
                reverse = decode_coupled_frozen_plans(
                    transmissions=dict(reversed(list(transmissions.items()))),
                    current_h_freq=current, physical_tti=t,
                )
                assert all(torch.equal(coupled[cell].band_sinrs[0], reverse[cell].band_sinrs[0])
                           for cell in (0,1))
                print('PHASE4_ROUND4_REAL_SIONNA_ORDER_INVARIANCE_PASS')
            out = network.step(
                decisions=decisions, transmissions=transmissions,
                current_h_freq=current,
                prefix_counts={cell:8 for cell in (0,1)},
            )
            assert out.physical_tti == t and len(out.cells) == 21
            for cell in range(21):
                total[cell] += out.cells[cell].reward
            if t < cfg.total_ttis - 1:
                assert all(v.tti_index == t + 1 for v in out.next_public.values())
            assert out.terminated == (t == cfg.total_ttis - 1)
        for cell in range(21):
            closed = local[cell].world.closed
            assert closed is not None and len(closed.costs) == 43
            assert closed.offered_bytes == (12 if cell < 2 else 0)
            assert closed.timely_bytes + closed.failed_bytes == closed.offered_bytes
            assert total[cell] == closed.reward
        print('PHASE4_ROUND4_21_LOCAL_SCHEDULER_BARRIER_PASS')
        print('PHASE4_ROUND4_ORIGINAL_PACKET_LEDGER_PASS')
        print('ROUND4_21_CELL_WORLD_GPU_PASS')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.device)


if __name__ == '__main__':
    main()
