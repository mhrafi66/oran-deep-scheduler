"""Architecture R Slice 5C4: real-Sionna failure-path accounting.

Two independent, intentionally synthetic PHY stress controls:

A. HARQ TB exhaustion: 8-byte packet, deadline at TTI 4, max 2 TXs.
   True channel is H_report*1e-4 at TTIs 1 and 2. Both Sionna TBLERs
   must be >= .99. NACK at TTI 2 triggers mandatory reserved retry;
   NACK at TTI 3 releases exhausted HARQ. Silence thereafter; original
   packet expires at TTI 5 and counts as 8 failed original bytes.

B. Deadline cuts off HARQ: 8-byte packet, deadline at TTI 1, one bad
   PHY transmission at TTI 1. At TTI 2 the first NACK is public but
   the expired original packet is dropped; no retry may be reserved.

Important semantics: max_transmissions is PER HARQ TB, not a permanent
per-original-packet transmission limit. In scenario A, the failed TB's
original byte range may become eligible for a *new* TB until deadline.
The test intentionally chooses silence after exhaustion, and asserts
that the range expires and the original-byte ledger is reconciled.
No private ACK, NACK, forced TB success, or oracle CSI is injected.
The PHY is Sionna-channel-derived SINR/TBLER with packet-world Bernoulli
link outcomes, not bit-level PDSCH decoding or a realistic fade model.
"""
from __future__ import annotations

import json
import time

import torch


def main() -> None:
    device = "cuda:0"
    if not torch.cuda.is_available():
        raise RuntimeError("An allocated CUDA GPU is required")
    torch.set_num_threads(4)
    torch.manual_seed(6115)
    torch.cuda.manual_seed_all(6115)

    print("R_SLICE5C4_CUDA_DIAGNOSTIC", {
        "torch_cuda_version": torch.version.cuda,
        "visible_device_count": torch.cuda.device_count(),
    }, flush=True)

    # Initialize the actual allocated GPU before using memory APIs.
    torch.cuda.set_device(0)
    probe = torch.zeros(1, device=device)
    torch.cuda.synchronize(0)
    del probe

    torch.cuda.reset_peak_memory_stats(0)
    print("R_SLICE5C4_CUDA_INITIALIZED_PASS", flush=True)
    start = time.perf_counter()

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

    with torch.no_grad():
        topology = generate_topology(TopologyConfig(
            batch_size=1, num_rings=1, num_ut_per_sector=1,
            seed=20261105, device=device,
        ))
        channel_config = ChannelConfig(
            carrier_frequency_hz=4e9, subcarrier_spacing_hz=30e3,
            num_rbs=18, subcarriers_per_rb=12, num_ofdm_symbols=1,
            antenna_mode="paper", device=device, seed=20261106,
        )
        h_report = FrequencyChannelRuntime(config=channel_config).generate(
            topology=topology, seed=20261106, batch_size=1,
        ).h_freq
        assert tuple(h_report.shape) == (1, 21, 4, 21, 192, 1, 216)
        serving = torch.arange(21, dtype=torch.long, device=device)[None]
        power_tensor = dbm_to_watt(
            44., precision=channel_config.precision, device=device,
        ) / channel_config.num_subcarriers
        noise_tensor = torch.as_tensor(
            BOLTZMANN_CONSTANT * 294. * channel_config.subcarrier_spacing_hz,
            dtype=torch.float32, device=device,
        )
        diag = compute_ideal_svd_rank_diagnostic(
            h_freq=h_report, serving_bs=serving, num_rbgs=18,
            tx_power_per_subcarrier_w=power_tensor,
            noise_power_per_subcarrier_w=noise_tensor,
        )
        extracted = extract_serving_mimo_rbg_channel(
            h_freq=h_report, serving_bs=serving, num_rbgs=18,
        )
        report = compute_ideal_svd_csi(
            h_serving_rbg=extracted.h_serving_rbg,
            rank1_rbg_score=diag.rank1_rbg_spectral_efficiency,
            rank2_rbg_score=diag.rank2_rbg_spectral_efficiency,
        )
        power = float(power_tensor.detach().cpu())
        noise = float(noise_tensor.detach().cpu())
        assert report.recommended_rank.device.type == "cuda"
        del diag, extracted

        # Deliberately unfavorable PHYSICAL channel. It must never be
        # passed to the radio provider, policy or transmitter freeze.
        h_bad = h_report * 1.0e-4
        la = LinkAdaptationConfig(device=device)

        def run_case(case: str, *, pdb_ttis: int, actor_ttis: tuple[int, ...]):
            assert case in ("exhaustion", "deadline")
            clock = Phase4CohortConfig(
                injection_ttis=3, max_deadline_ttis=5,
                max_ack_delay_ttis=2,
            )
            cells = {}
            for cid in range(21):
                packet = Phase4PacketWorld(
                    num_ues=40, origin_cell_id=cid,
                    flows=[QoSFlowSpec(0, "critical", 1, 10,
                                       pdb_ttis=pdb_ttis)],
                    feedback_delay_ttis=1, max_transmissions=2,
                    seed=20261107 + cid,
                )
                grants = NRGrantAssembler(
                    bandwidth=NRBandwidthPart(18, 1),
                    region=PDSCHDataRegion(), channel_num_prbs=18,
                )

                def no_direct_link(*_args):
                    raise RuntimeError("Only the synchronized physical barrier may decode")

                if cid == 0:
                    def provider(public):
                        if public.tti_index not in actor_ttis:
                            return None
                        return svd_report_to_radio(
                            report=report,
                            local_to_global={0: 0}, admitted_ues=(0,),
                            report_tti=0, decision_tti=public.tti_index,
                            power_per_subcarrier_w=power,
                            noise_per_subcarrier_w=noise,
                        )
                else:
                    provider = None
                world = Phase4TrainingWorld(
                    packet_world=packet, grants=grants,
                    class_by_flow={(0, "critical"): cid % 3},
                    link_provider=no_direct_link, radio_provider=provider,
                    admitted_ues=(0,), config=clock,
                    require_radio_for_step=False,
                )
                cells[cid] = LocalCell(world, {0: cid}, la)
            network = Phase4JointWorld(cells)
            network.reset(initial_arrivals={
                0: [FlowPacketArrival(0, "critical", 8)],
            })

            def silence(tti: int):
                decision = DownlinkSchedulingDecision(
                    CellAllocation(torch.full(
                        (8, 18), -1, dtype=torch.long, device=device,
                    )), (0,), None,
                )
                return (
                    {cid: decision for cid in range(21)},
                    {cid: SilentCell(cid, tti) for cid in range(21)},
                )

            warm_decisions, warm_transmissions = silence(0)
            warm = network.step(
                decisions=warm_decisions, transmissions=warm_transmissions,
                current_h_freq=h_report,
            )
            assert warm.physical_tti == 0 and not warm.terminated
            print("R_SLICE5C4_CAUSAL_WARMUP_PASS", case, flush=True)

            # Reset the actor RNG to the previously GPU-accepted test seed
            # for a reproducible nonempty untrained R scheduling action.
            torch.manual_seed(6115)
            torch.cuda.manual_seed_all(6115)
            actor = RRelationalActor().to(device).eval()
            rewards = {cid: warm.cells[cid].reward for cid in range(21)}
            original_reservation = None

            for t in actor_ttis:
                state = network.states[0]
                assert state.tti_index == t
                assert state.tensors.report_tti == 0
                assert state.tensors.radio_complete
                state.require_training_ready()
                if t == 1:
                    assert state.packets.harq == ()
                    assert state.retry_reservations == ()
                else:
                    assert t == 2 and case == "exhaustion"
                    assert state.packets.nack_ues == (0,)
                    assert len(state.packets.harq) == 1
                    assert state.packets.harq[0].state == "retransmit"
                    assert state.packets.harq[0].attempts == 1
                    assert len(state.retry_reservations) == 1
                    original_reservation = state.retry_reservations[0]
                    for rbg in original_reservation.rbgs:
                        assert float(state.tensors.rbg[rbg, 2]) == 0.
                        assert float(state.tensors.edge[0, rbg, 7]) == 0.
                    print("R_SLICE5C4_PUBLIC_NACK_RETRY_READY_PASS", flush=True)

                candidates = shortlist_with_required_retries(state, (0,))
                assert 0 in candidates
                obs = from_phase4(state.tensors, candidates).to(device)
                trace = actor(obs, greedy=False)
                assert torch.isfinite(trace.logp).item()
                if original_reservation is not None:
                    for rbg in original_reservation.rbgs:
                        assert not bool((trace.allocation.candidate_by_user_slot[:, rbg] >= 0).any())
                bridged = bridge_r_action(
                    state=state, observation=obs, trace=trace,
                    reported_csi=report, local_to_global={0: 0},
                    serving_cell_index=0, tx_power_w=power,
                    noise_power_w=noise, subcarriers_per_rbg=12,
                )
                assert bridged.transmission.decision_tti == t
                assert bridged.transmission.report_tti == 0
                assert len(bridged.transmission.bands) >= 1
                if original_reservation is not None:
                    assert bridged.retried_local_ues == (0,)
                    assert tuple(b.rbg_index for b in bridged.transmission.bands) == original_reservation.rbgs
                    assert all(len(b.layer_ue_position) == original_reservation.num_layers
                               for b in bridged.transmission.bands)
                    assert abs(float(trace.logp.detach().cpu())) < 1e-9
                    print("R_SLICE5C4_FORCED_HARQ_RETRY_UNCHANGED_PASS", flush=True)

                decisions, transmissions = silence(t)
                decisions[0] = bridged.decision
                transmissions[0] = bridged.transmission
                # Inspection uses true current H only AFTER the bridge freezes
                # the actor action. The public observation retains TTI-0 CSI.
                decoded = decode_coupled_frozen_plans(
                    transmissions=transmissions, current_h_freq=h_bad,
                    physical_tti=t,
                )
                forced_mcs = (
                    {bridged.decision.queue_ue_by_candidate.index(0):
                     original_reservation.mcs_index}
                    if original_reservation is not None else None
                )
                links = finalize_causal_whole_grant_links(
                    plan=bridged.transmission, outcome=decoded[0], config=la,
                    forced_mcs_by_candidate=forced_mcs,
                )
                sized = cells[0].world.grants.size(cells[0].world.grants.plan(
                    allocation=bridged.decision.allocation,
                    queue_ue_by_candidate=bridged.decision.queue_ue_by_candidate,
                    whole_links=links,
                ))
                assert len(sized) == 1
                grant = sized[0]
                assert grant.payload_capacity_bytes >= 8
                assert grant.plan.tbler >= 0.99, (
                    "Sionna-derived link does not reliably fail under the fade"
                )
                if original_reservation is not None:
                    assert grant.plan.assigned_rbgs == original_reservation.rbgs
                    assert grant.plan.num_layers == original_reservation.num_layers
                    assert grant.plan.mcs_index == original_reservation.mcs_index
                    assert grant.payload_capacity_bytes == original_reservation.payload_capacity_bytes
                print("R_SLICE5C4_REAL_PHY_FAILURE_DIAGNOSTIC", json.dumps({
                    "case": case, "tti": t, "report_tti": 0,
                    "physical_channel_scale": 1.0e-4,
                    "tbler": grant.plan.tbler,
                    "mcs": grant.plan.mcs_index,
                    "rbgs": list(grant.plan.assigned_rbgs),
                    "capacity_bytes": grant.payload_capacity_bytes,
                    "nack_ues": list(state.packets.nack_ues),
                    "retried_local_ues": list(bridged.retried_local_ues),
                    "logp": float(trace.logp.detach().cpu()),
                }, sort_keys=True), flush=True)
                transition = network.step(
                    decisions=decisions, transmissions=transmissions,
                    current_h_freq=h_bad, prefix_counts={0: 8},
                )
                assert transition.physical_tti == t and not transition.terminated
                assert transition.cells[0].scheduled.scheduled_tb_count == 1
                assert len(transition.cells[0].costs) == 43
                assert all(transition.cells[cid].scheduled.scheduled_tb_count == 0
                           for cid in range(1, 21))
                for cid in range(21):
                    rewards[cid] += transition.cells[cid].reward

            # After this point we deliberately schedule no NEW transmissions;
            # this isolates HARQ exhaustion and deadline behavior.
            next_tti = actor_ttis[-1] + 1
            state = network.states[0]
            assert state.tti_index == next_tti
            assert state.packets.nack_ues == (0,)
            assert state.packets.harq == ()
            assert state.retry_reservations == ()
            totals_now = cells[0].world.packet_world.totals()
            if case == "exhaustion":
                assert next_tti == 3
                # Max 2 attempts applies to this TB; it is NOT a permanent
                # per-packet prohibition on starting a fresh TB.
                assert totals_now["attempts"] == 2
                assert totals_now["nacks"] == 2
                assert totals_now["unresolved_original_bytes"] == 8
                assert state.packets.total_backlog_bytes == 8
                assert state.packets.flows[0].eligible_unsent_bytes == 8
                assert not any(e.kind == "failed" for e in state.packets.new_public_events)
                print("R_SLICE5C4_HARQ_TB_EXHAUSTED_PASS", {
                    "tti": next_tti, "max_transmissions_per_tb": 2,
                    "fresh_tb_still_eligible_before_deadline": True,
                }, flush=True)
            else:
                assert case == "deadline" and next_tti == 2
                assert totals_now["attempts"] == 1
                assert totals_now["nacks"] == 1
                assert totals_now["failed_original_bytes"] == 8
                assert totals_now["unresolved_original_bytes"] == 0
                assert state.packets.total_backlog_bytes == 0
                assert any(e.kind == "failed" for e in state.packets.new_public_events)
                print("R_SLICE5C4_DEADLINE_BLOCKED_RETRY_PASS", flush=True)

            observed_expiration = case == "deadline"
            for t in range(next_tti, clock.total_ttis):
                silent_decisions, silent_transmissions = silence(t)
                transition = network.step(
                    decisions=silent_decisions, transmissions=silent_transmissions,
                    current_h_freq=h_report,
                )
                assert transition.physical_tti == t
                assert transition.cells[0].scheduled.scheduled_tb_count == 0
                for cid in range(21):
                    rewards[cid] += transition.cells[cid].reward
                if case == "exhaustion" and t == 4:
                    # The TTI-4 silent step advances public state to 5,
                    # which is the first TTI AFTER packet deadline 4.
                    public = network.states[0]
                    assert public.tti_index == 5
                    assert public.packets.harq == ()
                    assert public.retry_reservations == ()
                    assert public.packets.total_backlog_bytes == 0
                    assert any(e.kind == "failed" for e in public.packets.new_public_events)
                    observed_expiration = True
                    print("R_SLICE5C4_ORIGINAL_PACKET_EXPIRED_PASS", flush=True)

            assert observed_expiration and transition.terminated
            totals = cells[0].world.packet_world.totals()
            expected_attempts = 2 if case == "exhaustion" else 1
            assert totals == {
                "offered_original_bytes": 8,
                "timely_original_bytes": 0,
                "failed_original_bytes": 8,
                "unresolved_original_bytes": 0,
                "acknowledged_unique_bytes": 0,
                "attempts": expected_attempts,
                "acks": 0,
                "nacks": expected_attempts,
                "pending_harq": 0,
            }, totals
            events = cells[0].world.packet_world.events()
            assert [event.kind for event in events] == ["offered", "failed"]
            assert len({event.packet_id for event in events}) == 1
            for cid in range(21):
                closed = cells[cid].world.closed
                assert closed is not None and len(closed.costs) == 43
                if cid == 0:
                    assert closed.offered_bytes == 8
                    assert closed.timely_bytes == 0 and closed.failed_bytes == 8
                else:
                    assert closed.offered_bytes == 0
                assert abs(rewards[cid] - closed.reward) < 1e-9
            print("R_SLICE5C4_LEDGER_RECONCILED_PASS", json.dumps({
                "case": case, "totals": totals,
                "events": [event.kind for event in events],
            }, sort_keys=True), flush=True)
            return totals

        exhaustion = run_case("exhaustion", pdb_ttis=5, actor_ttis=(1, 2))
        deadline = run_case("deadline", pdb_ttis=2, actor_ttis=(1,))
        assert exhaustion["failed_original_bytes"] == 8
        assert deadline["failed_original_bytes"] == 8

    torch.cuda.synchronize(0)
    print("R_SLICE5C4_METRICS", json.dumps({
        "device": device,
        "cases": ["harq_tb_exhaustion", "deadline_blocks_retry"],
        "declared_cells_each_case": 21,
        "active_R_cells_each_case": 1,
        "total_actor_action_ttis": 3,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "untrained_actor": True, "ppo_updates": 0,
    }, sort_keys=True), flush=True)
    print("R_SLICE5C4_FAILURE_PATH_GPU_ACCEPTANCE_PASS", flush=True)


if __name__ == "__main__":
    main()
