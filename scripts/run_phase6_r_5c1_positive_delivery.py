"""Architecture R Slice 5B GPU acceptance: a real action and real Sionna PHY.

TTI 0 publishes a report (no actor action). At TTI 1, one local R actor freezes a plan before the trusted decoder
uses the stationary current channel. The other 20 cells are silent. Packet ACK/drain is simulated.
No PPO update; no policy performance or realistic aging claim.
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
        clock = Phase4CohortConfig(injection_ttis=2, max_deadline_ttis=4,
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
                    if public.tti_index != 1:
                        return None
                    return svd_report_to_radio(
                        report=report,
                        local_to_global={0: physical_cell},
                        admitted_ues=(0,), report_tti=0, decision_tti=1,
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
        print('R_SLICE5C1_CAUSAL_WARMUP_TTI0_PASS', flush=True)
        public_t1 = network.states
        assert public_t1[0].tti_index == public_t1[1].tti_index == 1
        for cell in (0,):
            state = public_t1[cell]
            assert state.tensors.report_tti == 0
            assert state.tensors.radio_complete
            state.require_training_ready()

        actor = RRelationalActor().to(device).eval()
        decisions, transmissions, traces = {}, {}, {}
        for cell in range(21):
            if cell != 0:
                decisions[cell], transmissions[cell] = d0[cell], SilentCell(cell, 1)
                continue
            state = public_t1[cell]
            candidates = shortlist_with_required_retries(state, (0,))
            obs = from_phase4(state.tensors, candidates).to(device)
            trace = actor(obs, greedy=False)
            assert torch.isfinite(trace.logp).item()
            bridged = bridge_r_action(
                state=state, observation=obs, trace=trace,
                reported_csi=report, local_to_global={0: cell},
                serving_cell_index=cell, tx_power_w=power,
                noise_power_w=noise, subcarriers_per_rbg=12,
            )
            assert torch.equal(trace.actions - 1,
                               trace.allocation.candidate_by_user_slot)
            assert tuple(bridged.decision.queue_ue_by_candidate) == (0,)
            assert bridged.transmission.decision_tti == 1
            assert bridged.transmission.report_tti == 0
            assert len(bridged.transmission.bands) >= 1, (
                'Untrained sampled actor chose silence on every RBG; '
                'retry with a different fixed actor sampling seed')
            decisions[cell] = bridged.decision
            transmissions[cell] = bridged.transmission
            traces[cell] = trace
        assert len(traces) == 1
        assert len(transmissions) == 21
        print('R_SLICE5C1_ACTOR_TO_FROZEN_PHY_PASS',
              {c:len(transmissions[c].bands) for c in traces}, flush=True)

        # All actor actions and report-based precoders are now immutable.
        # Only now give the STATIC current channel to the trusted decoder.
        H_current = H_report  # Stationary-channel positive control.
        del diag, extracted
        assert tuple(H_current.shape) == (1, 21, 4, 21, 192, 1, 216)
        outcomes = decode_coupled_frozen_plans(
            transmissions=transmissions, current_h_freq=H_current,
            physical_tti=1,
        )
        assert set(outcomes) == {0}
        assert all(len(outcomes[c].band_sinrs) == len(transmissions[c].bands)
                   for c in (0,))
        links = finalize_causal_whole_grant_links(
            plan=transmissions[0], outcome=outcomes[0], config=la,
        )
        grants0 = cells[0].world.grants
        sized = grants0.size(grants0.plan(
            allocation=decisions[0].allocation,
            queue_ue_by_candidate=decisions[0].queue_ue_by_candidate,
            whole_links=links,
        ))
        details = [{
            'mcs': g.plan.mcs_index,
            'tbler': g.plan.tbler,
            'payload_capacity_bytes': g.payload_capacity_bytes,
            'rbgs': list(g.plan.assigned_rbgs),
        } for g in sized]
        print('R_SLICE5C1_REAL_PHY_GRANT_DIAGNOSTIC',
              json.dumps(details), flush=True)
        assert len(sized) == 1 and sized[0].payload_capacity_bytes >= 8, (
            'Grant cannot hold the full 8-byte original packet'
        )
        print('R_SLICE5C1_STATIC_SIONNA_DECODE_PASS', flush=True)

        # The joint-world barrier computes real SINR, Sionna link abstraction,
        # packet-world transport blocks, and true ledger increments.
        physical = network.step(decisions=decisions, transmissions=transmissions,
                                current_h_freq=H_current,
                                prefix_counts={0:8})
        assert physical.physical_tti == 1 and not physical.terminated
        assert len(physical.cells) == 21
        assert all(len(physical.cells[c].costs) == 43 for c in (0,))
        assert all(physical.cells[c].scheduled.scheduled_tb_count > 0
                   for c in (0,))
        assert all(physical.cells[c].scheduled.scheduled_tb_count == 0
                   for c in range(1, 21))
        print('R_SLICE5C1_ONE_REAL_PHYSICAL_ACTION_TTI_PASS', flush=True)

        rewards = {i: warm.cells[i].reward + physical.cells[i].reward
                   for i in range(21)}
        for t in range(2, clock.total_ttis):
            d, plans = silence(t)
            result = network.step(decisions=d, transmissions=plans,
                                  current_h_freq=H_current)
            assert result.physical_tti == t
            for c in range(21):
                rewards[c] += result.cells[c].reward
        assert result.terminated
        print('R_SLICE5C1_PACKET_TOTALS',
              cells[0].world.packet_world.totals(), flush=True)
        print('R_SLICE5C1_PACKET_EVENTS',
              [e.kind for e in cells[0].world.packet_world.events()],
              flush=True)
        for c in range(21):
            closed = cells[c].world.closed
            assert closed is not None and len(closed.costs) == 43
            if c in (0,):
                assert closed.offered_bytes == 8
                assert closed.timely_bytes == 8 and closed.failed_bytes == 0
            else:
                assert closed.offered_bytes == 0
            assert abs(rewards[c] - closed.reward) < 1e-9
        print('R_SLICE5C1_POSITIVE_ACKED_ORIGINAL_PACKET_PASS',
              {c: {'timely_bytes': cells[c].world.closed.timely_bytes,
                   'failed_bytes': cells[c].world.closed.failed_bytes}
               for c in (0,)}, flush=True)

    torch.cuda.synchronize(0)
    print('R_SLICE5C1_METRICS', json.dumps({
        'device':device, 'active_R_cells':1,
        'declared_cells':21, 'actor_action_ttis':1,
        'total_physical_ttis_including_drain':clock.total_ttis,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
        'elapsed_seconds':round(time.perf_counter()-start,3),
        'untrained_actor':True, 'ppo_updates':0,
        'report_tti':0,'action_and_decode_tti':1,
    }, sort_keys=True), flush=True)
    print('R_SLICE5C1_POSITIVE_CONTROL_GPU_ACCEPTANCE_PASS',flush=True)

if __name__ == '__main__':
    main()
