"""Architecture R: repeated fresh real-Sionna on-policy PPO training.

Each episode uses a new seeded 21-cell topology and channel with one active
R-controlled cell and 20 silent cells. The channel is held stationary WITHIN
an episode, with causal t-1 published CSI and true link-abstraction ACK/NACK.
All 10 physical TTIs, delayed feedback, 21-cell critic inputs and 43 costs are
retained. This is an engineering training campaign, NOT full multi-cell or
mobility/CSI-aging reproduction of the paper.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_physical_trajectory import (
    RPhysicalTrajectoryCollector, RRecordedDecision,
)
from oran_scheduler.rl.phase6_r_physical_values import (
    RPhysicalCriticFrame, no_published_intercell_links, evaluate_physical_critic,
)
from oran_scheduler.rl.phase6_r_prefix_ppo import RFrozenMultipliers
from oran_scheduler.rl.phase6_r_physical_minibatch import prepare_physical_ppo_minibatch
from oran_scheduler.rl.phase6_r_iterative_training import run_campaign


def produce_physical_episode(actor, critic, episode: int, seed_base: int):
    """Exactly one fresh physical episode under the CURRENT on-policy actor."""
    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from sionna.phy.utils import dbm_to_watt
    from oran_scheduler.simulator.topology import TopologyConfig, generate_topology
    from oran_scheduler.simulator.channel import ChannelConfig, FrequencyChannelRuntime
    from oran_scheduler.phy.rank_diagnostic import compute_ideal_svd_rank_diagnostic
    from oran_scheduler.phy.csi import compute_ideal_svd_csi, extract_serving_mimo_rbg_channel
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    from oran_scheduler.simulator.phase6_r_report_adapter import svd_report_to_radio
    from oran_scheduler.simulator.phase6_r_phy_bridge import bridge_r_action, shortlist_with_required_retries
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
    from oran_scheduler.simulator.service_aware_nr_grants import (
        NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion,
    )
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.schedulers.allocation import CellAllocation

    device = str(next(actor.parameters()).device)
    if device != 'cuda:0' or next(critic.parameters()).device != next(actor.parameters()).device:
        raise ValueError('Use one visible allocated cuda:0 GPU')
    if torch.is_grad_enabled():
        # The experiment never stores a physical/autograd graph; only policy
        # replay and optimization later may enable grad.
        raise RuntimeError('Physical collection must run inside torch.no_grad()')

    epseed = seed_base + episode * 1009
    torch.manual_seed(epseed)
    torch.cuda.manual_seed_all(epseed)
    t_start = time.perf_counter()
    # Vary packet demand across episodes; stay below the reduced-band TB size.
    packet_bytes = (8, 16, 32)[episode % 3]
    topo = generate_topology(TopologyConfig(
        batch_size=1, num_rings=1, num_ut_per_sector=1,
        seed=epseed + 1, device=device,
    ))
    cfg = ChannelConfig(
        carrier_frequency_hz=4e9, subcarrier_spacing_hz=30e3,
        num_rbs=18, subcarriers_per_rb=12, num_ofdm_symbols=1,
        antenna_mode='paper', device=device, seed=epseed + 2,
    )
    H_report = FrequencyChannelRuntime(config=cfg).generate(
        topology=topo, seed=epseed + 2, batch_size=1,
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
    del diag, extracted

    clock = Phase4CohortConfig(
        injection_ttis=4, max_deadline_ttis=4, max_ack_delay_ttis=2,
    )
    la = LinkAdaptationConfig(device=device)
    cells = {}
    for cell in range(21):
        packet = Phase4PacketWorld(
            num_ues=40, origin_cell_id=cell,
            flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=4)],
            feedback_delay_ttis=1, max_transmissions=2,
            seed=epseed + 30 + cell,
        )
        grants = NRGrantAssembler(
            bandwidth=NRBandwidthPart(18, 1),
            region=PDSCHDataRegion(), channel_num_prbs=18,
        )
        def no_direct_link(*_args):
            raise RuntimeError('Only the synchronized physical barrier may decode')
        def provider(public, physical_cell=cell):
            t = public.tti_index
            if not 1 <= t < clock.total_ttis:
                return None
            # No future channel/decode information reaches actor or critic.
            return svd_report_to_radio(
                report=report, local_to_global={0: physical_cell},
                admitted_ues=(0,), report_tti=t-1, decision_tti=t,
                power_per_subcarrier_w=power,
                noise_per_subcarrier_w=noise,
            )
        world = Phase4TrainingWorld(
            packet_world=packet, grants=grants,
            class_by_flow={(0, 'critical'): cell % 3},
            link_provider=no_direct_link, radio_provider=provider,
            admitted_ues=(0,), config=clock,
            require_radio_for_step=False,
        )
        cells[cell] = LocalCell(world, {0: cell}, la)

    network = Phase4JointWorld(cells)
    network.reset(initial_arrivals={
        0: [FlowPacketArrival(0, 'critical', packet_bytes)],
    })
    collector = RPhysicalTrajectoryCollector()
    critic_frames = []

    def silence(t):
        decision = DownlinkSchedulingDecision(
            CellAllocation(torch.full((8,18), -1, dtype=torch.long, device=device)),
            (0,), None,
        )
        return ({cid: decision for cid in range(21)},
                {cid: SilentCell(cid,t) for cid in range(21)})

    d0, p0 = silence(0)
    warm = network.step(decisions=d0, transmissions=p0, current_h_freq=H_report)
    assert warm.physical_tti == 0 and not warm.terminated
    collector.append(warm)
    rewards = {cid: warm.cells[cid].reward for cid in range(21)}
    active_action_ttis = []
    for t in (1, 2, 3):
        state = network.states[0]
        assert state.tti_index == t and state.tensors.report_tti == t-1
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
        assert torch.equal(trace.actions - 1, trace.allocation.candidate_by_user_slot)
        policy_record = RRecordedDecision.capture(
            observation=obs, full_public=state.tensors, trace=trace,
            forced_retry_ues=bridged.retried_local_ues,
        )
        critic_frames.append(RPhysicalCriticFrame.capture(
            tti_index=t,
            cells={cid: network.states[cid].tensors for cid in range(21)},
            links=no_published_intercell_links(decision_tti=t),
            actors={0: policy_record},
        ))
        decisions, transmissions = silence(t)
        decisions[0], transmissions[0] = bridged.decision, bridged.transmission
        incoming = ({0: (FlowPacketArrival(0, 'critical', packet_bytes),)}
                    if t in (1, 2) else None)
        tr = network.step(
            decisions=decisions, transmissions=transmissions,
            current_h_freq=H_report, next_arrivals=incoming,
            prefix_counts={0: 8},
        )
        assert tr.physical_tti == t and not tr.terminated
        collector.append(tr, actors={0: policy_record})
        assert len(tr.cells[0].costs) == 43
        assert all(tr.cells[c].scheduled.scheduled_tb_count == 0 for c in range(1, 21))
        for cid in range(21):
            rewards[cid] += tr.cells[cid].reward
        active_action_ttis.append(t)

    for t in range(4, clock.total_ttis):
        critic_frames.append(RPhysicalCriticFrame.capture(
            tti_index=t,
            cells={cid: network.states[cid].tensors for cid in range(21)},
            links=no_published_intercell_links(decision_tti=t),
        ))
        decisions, transmissions = silence(t)
        tr = network.step(decisions=decisions, transmissions=transmissions,
                          current_h_freq=H_report)
        assert tr.physical_tti == t
        collector.append(tr)
        for cid in range(21):
            rewards[cid] += tr.cells[cid].reward
    assert tr.terminated
    rollout = collector.freeze(require_terminal=True)
    feedback = rollout.physical_feedback
    assert feedback.shape == (clock.total_ttis, 21, 44)
    assert rollout.actor_ttis == tuple(active_action_ttis)
    assert not rollout.at(0).actors and not feedback[0, :, 0].any()
    assert len(critic_frames) == clock.total_ttis - 1
    for cid in range(21):
        closed = cells[cid].world.closed
        assert closed is not None and len(closed.costs) == 43
        actual = feedback[:, cid, :].sum(0)
        expected = torch.tensor((closed.reward, *closed.costs), dtype=actual.dtype)
        assert torch.allclose(actual, expected, atol=1e-9, rtol=1e-7)
        assert abs(rewards[cid] - closed.reward) < 1e-9
    totals = cells[0].world.packet_world.totals()
    assert totals['offered_original_bytes'] == 3 * packet_bytes
    assert totals['unresolved_original_bytes'] == 0
    assert totals['pending_harq'] == 0
    assert totals['timely_original_bytes'] + totals['failed_original_bytes'] == 3 * packet_bytes
    multipliers = RFrozenMultipliers.snapshot(torch.zeros(21,43))
    prepared = evaluate_physical_critic(
        trajectory=rollout, frames=critic_frames, critic=critic,
        frozen_multipliers=multipliers, physical_lambda=.95,
    )
    assert prepared.physical_ttis == tuple(range(1, clock.total_ttis))
    assert prepared.frozen_values.shape == (9,9,21,44)
    assert not prepared.genuine[3:].any()
    assert not prepared.genuine[:,:,1:].any()
    minibatch = prepare_physical_ppo_minibatch(
        trajectory=rollout, frames=critic_frames, prepared=prepared,
    )
    assert minibatch.timeline == tuple(range(1,clock.total_ttis))
    assert minibatch.actor_presence[:,0].tolist() == [True]*3+[False]*6
    assert not minibatch.genuine[3:].any()
    assert not minibatch.genuine[:,:,1:].any()
    stats = {
        'seed': epseed,
        'packet_bytes_per_offer': packet_bytes,
        'offered_original_bytes': totals['offered_original_bytes'],
        'timely_original_bytes': totals['timely_original_bytes'],
        'failed_original_bytes': totals['failed_original_bytes'],
        'acks': totals['acks'], 'nacks': totals['nacks'],
        'physical_ttis': clock.total_ttis,
        'genuine_actor_stages': minibatch.active_stage_count,
        'avg_reward_active_cell_per_tti': float(feedback[:,0,0].mean()),
        'total_cost_active_cell': float(feedback[:,0,1:].sum()),
        'collection_seconds': round(time.perf_counter()-t_start,3),
    }
    # Explicitly free this episode's massive Sionna tensors before the next.
    del H_report, network, cells, report, topo
    gc.collect()
    return minibatch, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes', type=int, default=2,
                   help='Total number of episodes in this campaign, including resumed episodes')
    p.add_argument('--seed', type=int, default=20261110)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--init-checkpoint', type=Path,
                   help='Trusted Slice 5E1 .pt file; omit for random initialization')
    p.add_argument('--actor-lr', type=float, default=1e-5)
    p.add_argument('--critic-lr', type=float, default=2e-5)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('An allocated CUDA GPU is required')
    torch.set_num_threads(4)
    torch.manual_seed(6115)
    torch.cuda.manual_seed_all(6115)
    torch.cuda.set_device(0)
    # Ensure CUDA context exists before using CUDA memory management.
    probe = torch.zeros(1,device='cuda:0'); del probe
    torch.cuda.reset_peak_memory_stats(0)
    print('R_SLICE5E2_GPU', torch.cuda.get_device_name(0), flush=True)
    actor = RRelationalActor().to('cuda:0').eval()
    critic = RNetworkV64().to('cuda:0').eval()
    # Acquisition has no autograd graph. PPO replay below enables gradients.
    def no_grad_producer(a, c, episode, seed):
        with torch.no_grad():
            return produce_physical_episode(a, c, episode, seed)
    run_campaign(
        actor=actor, critic=critic, episode_producer=no_grad_producer,
        run_dir=args.run_dir.expanduser(), episodes=args.episodes, seed=args.seed,
        actor_lr=args.actor_lr, critic_lr=args.critic_lr,
        resume=args.resume, init_checkpoint=(args.init_checkpoint.expanduser()
                                            if args.init_checkpoint else None),
    )
    torch.cuda.synchronize(0)
    print('R_SLICE5E2_ON_POLICY_TRAINING_ACCEPTANCE_PASS',
          {'episodes_requested':args.episodes,
           'gpu_peak_allocated':torch.cuda.max_memory_allocated(0),
           'gpu_peak_reserved':torch.cuda.max_memory_reserved(0)}, flush=True)

if __name__ == '__main__':
    main()
