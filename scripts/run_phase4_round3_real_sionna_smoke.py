"""Phase IV Round 3: a REAL generated-Sionna -> frozen-TX -> NR TB ->
original-packet/ACK -> 43-cost closed-cohort smoke.

One local scheduling instance; neighboring transmitters are STILL isotropic
and the radio feature source is an ideal-SVD reporting surrogate. These are
explicitly not a 21-cell coupled environment or a learned policy.
"""
from __future__ import annotations

import argparse
import torch


def run(device: str):
    if not torch.cuda.is_available() or not device.startswith('cuda:'):
        raise RuntimeError('Use a Slurm-allocated CUDA device, preferably cuda:0')
    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from sionna.phy.utils import dbm_to_watt

    from oran_scheduler.simulator.channel import ChannelConfig
    from oran_scheduler.simulator.topology import (
        TopologyConfig, generate_topology, subset_topology_ues,
    )
    from oran_scheduler.simulator.temporal_channel import VelocityWindowFrequencyChannelRuntime
    from oran_scheduler.simulator.cell_association import build_cell_association
    from oran_scheduler.phy.rank_diagnostic import compute_ideal_svd_rank_diagnostic
    from oran_scheduler.phy.csi import compute_ideal_svd_csi, extract_serving_mimo_rbg_channel
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    from oran_scheduler.schedulers.allocation import CellAllocation
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_causal_phy import (
        freeze_transmitter_from_report, decode_frozen_plan, finalize_causal_whole_grant_links,
    )
    from oran_scheduler.simulator.phase4_training_world import (
        Phase4TrainingWorld, Phase4CohortConfig,
    )
    from oran_scheduler.simulator.phase4_observation import PublishedRadioTensors
    from oran_scheduler.simulator.service_aware_nr_grants import (
        NRBandwidthPart, PDSCHDataRegion, NRGrantAssembler,
    )
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival

    cfg = Phase4CohortConfig(injection_ttis=1, max_deadline_ttis=2,
                              max_ack_delay_ttis=2)
    with torch.no_grad():
        topology = generate_topology(TopologyConfig(
            batch_size=1, num_rings=1, num_ut_per_sector=1, seed=321, device=device,
        ))
        topology = subset_topology_ues(
            topology=topology,
            global_ue_indices=torch.tensor([0, 1], dtype=torch.long, device=device),
        )
        chan = ChannelConfig(
            carrier_frequency_hz=4.e9, subcarrier_spacing_hz=30e3,
            num_rbs=18, subcarriers_per_rb=12, num_ofdm_symbols=1,
            antenna_mode='paper', device=device, seed=141,
        )
        runtime = VelocityWindowFrequencyChannelRuntime(config=chan)
        window = runtime.generate_window(
            topology=topology, seed=987, batch_size=1,
            num_ttis=cfg.total_ttis, tti_duration_s=cfg.tti_duration_s,
        )
        # VelocityWindow output is handled by the same tested Task-7 frame source.
        from oran_scheduler.simulator.service_aware_temporal_csi import TemporalWindowFrameSource
        frames = TemporalWindowFrameSource(window)
        first = frames(0)
        association = build_cell_association(h_freq=first, precision=chan.precision)
        serving = association.serving_bs
        cell = int(torch.argmax(association.num_ues_per_cell[0]).item())
        candidate = torch.nonzero(serving[0] == cell, as_tuple=False).flatten()[:1]
        if candidate.numel() != 1:
            raise RuntimeError('Could not find candidate UE in target cell')
        power = dbm_to_watt(44., precision=chan.precision, device=device) / chan.num_subcarriers
        noise = torch.as_tensor(
            BOLTZMANN_CONSTANT * 294. * chan.subcarrier_spacing_hz,
            dtype=torch.float32, device=device,
        )
        power_scalar = float(power.detach().cpu().item())
        noise_scalar = float(noise.detach().cpu().item())
        la = LinkAdaptationConfig(device=device)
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
        # Bootstrap at report t=0: subsequent physical TTIs use this published
        # report and its age; no hidden future frame can enter TX planning.
        score = rank.rank1_rbg_spectral_efficiency[0, candidate[0]].detach().cpu()
        physical_ue = int(candidate[0].item())

        def published_features(public):
            t = public.tti_index
            r = torch.zeros(40, 4, dtype=torch.float32)
            valid = torch.zeros(40, dtype=torch.bool)
            valid[0] = True
            rank_scalar = float(report.recommended_rank[0, physical_ue].item())
            r[0] = torch.tensor([
                float(score.mean().clamp(0, 8)) / 8.,
                float(score.mean().clamp(0, 8)) / 8.,
                rank_scalar / 2., min(1., t / 32.),
            ])
            edges = torch.zeros(40, 18, 8)
            edge_valid = torch.zeros(40, 18, dtype=torch.bool)
            edge_valid[0, :] = True
            edges[0, :, 0] = score.clamp(0, 8) / 8.
            edges[0, :, 2] = min(1., t / 32.)
            edges[0, :, 5] = 1.
            edges[0, :, 7] = 1.
            pairs = torch.zeros(18, 40, 40, 4)
            pairs[:, 0, 0, 0:3] = 1.
            rbgs = torch.zeros(18, 6)
            rbgs[:, 0] = 1./16.
            rbgs[:, 1] = torch.arange(18, dtype=torch.float32) / 17.
            rbgs[:, 2] = 1.
            return PublishedRadioTensors(
                report_tti=0, ue_radio=r, report_valid=valid,
                edge=edges, edge_valid=edge_valid, pair=pairs, rbg=rbgs,
                source_id='published:ideal-SVD-surrogate',
            )

        mutated_true_sinr = [False]
        retry_fixture = [False]
        def physical_links(public, decision, retries):
            if not bool((decision.allocation.candidate_by_user_slot >= 0).any()):
                return {}
            t = public.tti_index
            tx_plan = freeze_transmitter_from_report(
                allocation=decision.allocation, candidate_ues=candidate,
                reported_csi=report, report_tti=0, decision_tti=t,
                subcarriers_per_rbg=12, serving_cell_index=cell,
                tx_power_w=power_scalar, noise_power_w=noise_scalar,
                tti_duration_s=cfg.tti_duration_s,
            )
            current = frames(t)
            decoded = decode_frozen_plan(
                tx_plan, current_h_freq=current, physical_tti=t,
            )
            forced = {0: retries[0].mcs_index} if retries else {}
            links = finalize_causal_whole_grant_links(
                plan=tx_plan, outcome=decoded, config=la,
                forced_mcs_by_candidate=forced,
            )
            if retries:
                assert links[0].mcs_index == retries[0].mcs_index
            if retry_fixture[0]:
                # Controlled HARQ edge case: only the decode Bernoulli is
                # forced; RZF, estimated MCS, actual SINR and TBS still run
                # through generated Sionna and its real grant assembler.
                link = links[0]
                from oran_scheduler.simulator.service_aware_nr_grants import WholeGrantLink
                links = {0: WholeGrantLink(
                    link.candidate_index, link.assigned_rbgs, link.mcs_index,
                    1. if t == 0 else 0., link.num_layers,
                )}

            # Independent changed-H receive-side counterfactual. The same
            # frozen RZF, MCS and TB geometry MUST be used.
            changed = current.clone()
            changed[0, physical_ue, :, cell, :, 0, :] *= 0.1
            altered = decode_frozen_plan(
                tx_plan, current_h_freq=changed, physical_tti=t,
            )
            alt_links = finalize_causal_whole_grant_links(
                plan=tx_plan, outcome=altered, config=la,
                forced_mcs_by_candidate=forced,
            )
            assert links.keys() == alt_links.keys()
            assert all(links[x].mcs_index == alt_links[x].mcs_index for x in links)
            mutated_true_sinr[0] = any(
                not torch.equal(x, y)
                for x, y in zip(decoded.band_sinrs, altered.band_sinrs)
            )
            return links

        packet = Phase4PacketWorld(
            num_ues=40, flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=2)],
            feedback_delay_ttis=1, max_transmissions=3, seed=11,
        )
        grants = NRGrantAssembler(
            bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(),
            channel_num_prbs=18,
        )
        env = Phase4TrainingWorld(
            packet_world=packet, grants=grants,
            class_by_flow={(0, 'critical'): 0}, link_provider=physical_links,
            radio_provider=published_features, config=cfg,
            admitted_ues=[0],
        )
        state = env.reset(initial_arrivals=[FlowPacketArrival(0, 'critical', 20)])
        state.require_training_ready()
        increment_sum = torch.zeros(44, dtype=torch.float64)
        while env.closed is None:
            t = env.state.tti_index
            selected = t == 0
            actions = torch.full((1, 18), -1, dtype=torch.long, device=device)
            if selected:
                # Use only report-derived ranking; exactly one candidate.
                rbgs = torch.topk(score, k=3).indices.tolist()
                actions[0, rbgs] = 0
            decision = DownlinkSchedulingDecision(
                CellAllocation(actions), (0,), None,
            )
            result = env.step(decision=decision, prefix_count=8)
            increment_sum += torch.tensor(result.reward_and_costs, dtype=torch.float64)
            if result.next_state is not None:
                result.next_state.require_training_ready()
        closed = env.closed
        assert closed.original_packet_count == 1
        assert closed.offered_bytes == 20
        assert closed.timely_bytes + closed.failed_bytes == 20
        assert packet.totals()['unresolved_original_bytes'] == 0
        expected = torch.tensor((closed.reward, *closed.costs), dtype=torch.float64)
        assert torch.allclose(increment_sum, expected, atol=1.e-12, rtol=0)
        assert mutated_true_sinr[0], 'Changed hidden physical channel had no observed SINR effect'
        assert len(closed.costs) == 43
        print('PHASE4_ROUND3_REAL_PHY_AND_PACKET_PASS')
        print('PHASE4_ROUND3_43_COST_LEDGER_PASS')
        print('PHASE4_ROUND3_CLOCK_AND_DRAIN_PASS')
        print('ROUND3_GPU_FINAL:', {'reward': closed.reward,
             'offered': closed.offered_bytes, 'timely': closed.timely_bytes,
             'failed': closed.failed_bytes, 'TTIs': cfg.total_ttis})

        # Second scenario: deliberately fail first TB, retry the EXACT grant
        # on t=1 with frozen original MCS, then receive a delayed timely ACK.
        retry_fixture[0] = True
        packet2 = Phase4PacketWorld(
            num_ues=40, flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=2)],
            feedback_delay_ttis=1, max_transmissions=3, seed=11,
        )
        env2 = Phase4TrainingWorld(
            packet_world=packet2, grants=grants,
            class_by_flow={(0, 'critical'): 0}, link_provider=physical_links,
            radio_provider=published_features, config=cfg, admitted_ues=[0],
        )
        env2.reset(initial_arrivals=[FlowPacketArrival(0, 'critical', 20)])
        while env2.closed is None:
            t = env2.state.tti_index
            selected = t == 0 or (t == 1 and any(
                x.state == 'retransmit' for x in env2.state.packets.harq
            ))
            actions = torch.full((1, 18), -1, dtype=torch.long, device=device)
            if selected:
                actions[0, torch.topk(score, k=3).indices.tolist()] = 0
            env2.step(decision=DownlinkSchedulingDecision(
                CellAllocation(actions), (0,), None,
            ), prefix_count=8)
        assert env2.closed.offered_bytes == 20
        assert env2.closed.timely_bytes == 20 and env2.closed.failed_bytes == 0
        assert packet2.totals()['attempts'] == 2
        assert packet2.totals()['acks'] == 1 and packet2.totals()['nacks'] == 1
        print('PHASE4_ROUND3_REAL_SIONNA_FIXED_MCS_RETRY_PASS')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.device)


if __name__ == '__main__':
    main()
