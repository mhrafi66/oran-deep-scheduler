#!/usr/bin/env python3
"""Bounded on-policy Architecture R training: 2-3 active cells, 2 UEs/cell.

Reuses the GPU-validated competitive world topology and R physical PPO learner.
This is a controlled reduced-band, stationary-in-episode experiment, not the
Nokia PF-Greedy fullband reproduction. No new actor/critic algorithms here.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

import run_phase6_r_competitive_eval as competition
from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_physical_trajectory import RPhysicalTrajectoryCollector, RRecordedDecision
from oran_scheduler.rl.phase6_r_physical_values import (
    RPhysicalCriticFrame, no_published_intercell_links, evaluate_physical_critic,
)
from oran_scheduler.rl.phase6_r_prefix_ppo import RFrozenMultipliers
from oran_scheduler.rl.phase6_r_physical_minibatch import prepare_physical_ppo_minibatch
from oran_scheduler.rl.phase6_r_iterative_training import FORMAT, run_campaign


def scenario_parameters(episode: int, seed: int) -> tuple[int, int]:
    """Fresh channel per episode; vary packet bytes on a balanced 3-cycle."""
    if not isinstance(episode, int) or episode < 0 or not isinstance(seed, int) or seed < 0:
        raise ValueError('episode and seed must be nonnegative integers')
    return seed + 1009 * episode, (64, 128, 256)[episode % 3]


def cohort_flow(active_cells: int, packet_bytes: int):
    from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival
    if active_cells not in (2, 3) or packet_bytes not in (64, 128, 256):
        raise ValueError('Invalid reduced multicell scenario')
    return {cid: tuple(FlowPacketArrival(u, 'critical', packet_bytes) for u in (0, 1))
            for cid in range(active_cells)}


def published_silent_radio(report_tti: int):
    """Explicitly missing reports for silent cells; never fabricate CSI."""
    from oran_scheduler.simulator.phase4_observation import PublishedRadioTensors
    if report_tti < 0:
        raise ValueError('No pre-warmup report')
    return PublishedRadioTensors(
        report_tti=report_tti,
        ue_radio=torch.zeros(40, 4),
        report_valid=torch.zeros(40, dtype=torch.bool),
        edge=torch.zeros(40, 18, 8),
        edge_valid=torch.zeros(40, 18, dtype=torch.bool),
        pair=torch.zeros(18, 40, 40, 4),
        rbg=torch.zeros(18, 6),
        source_id='published:no-report-silent-cell',
    )


def make_critic_ready_world(seed, active_cells, report, power, noise, clock, device, *, corrected=False):
    from oran_scheduler.simulator.phase4_objective import Phase4DualController
    """Physical world matches competition; silent cells publish INVALID radio."""
    from oran_scheduler.simulator.phase6_r_report_adapter import svd_report_to_radio
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld
    from oran_scheduler.simulator.service_aware_nr_grants import (
        NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion,
    )
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig

    la = LinkAdaptationConfig(device=device)
    cells = {}
    for cid in range(21):
        active = cid < active_cells
        local = {u: 2*cid + u for u in (0, 1)} if active else {}
        packet = Phase4PacketWorld(
            num_ues=40, origin_cell_id=cid,
            flows=[QoSFlowSpec(u, 'critical', 1, 10, pdb_ttis=4) for u in (0, 1)],
            feedback_delay_ttis=1, max_transmissions=2, seed=seed+30+cid,
        )
        grants = NRGrantAssembler(
            bandwidth=NRBandwidthPart(18, 1), region=PDSCHDataRegion(), channel_num_prbs=18)

        def no_link(*_):
            raise RuntimeError('Only synchronized 21-cell PHY decoder is permitted')

        def provider(public, mapping=local, is_active=active):
            t = public.tti_index
            if t < 1 or t >= clock.total_ttis:
                return None
            if not is_active:
                return published_silent_radio(t-1)
            return svd_report_to_radio(
                report=report, local_to_global=mapping, admitted_ues=(0, 1),
                report_tti=t-1, decision_tti=t,
                power_per_subcarrier_w=power, noise_per_subcarrier_w=noise,
            )

        world = Phase4TrainingWorld(
            packet_world=packet, grants=grants,
            class_by_flow={(u, 'critical'): u for u in (0, 1)},
            link_provider=no_link, radio_provider=provider,
            admitted_ues=(0, 1), config=clock, require_radio_for_step=False,
            dual=Phase4DualController(initial=0.) if corrected else None,
        )
        cells[cid] = LocalCell(world, local, la)
    return Phase4JointWorld(cells, align_grant_re=corrected), cells


def produce_competitive_episode(actor, critic, episode, seed_base, active_cells, *, corrected=False):
    """One CURRENT-policy Sionna episode; no autograd or synthetic feedback."""
    from oran_scheduler.simulator.phase6_r_phy_bridge import bridge_r_action, shortlist_with_required_retries
    from oran_scheduler.simulator.phase4_training_world import Phase4CohortConfig

    if torch.is_grad_enabled():
        raise RuntimeError('Physical rollout must not build an autograd graph')
    device = str(next(actor.parameters()).device)
    if device != 'cuda:0' or next(critic.parameters()).device != next(actor.parameters()).device:
        raise RuntimeError('Actor and critic must be on allocated cuda:0')
    epseed, packet_bytes = scenario_parameters(episode, seed_base)
    torch.manual_seed(epseed)
    torch.cuda.manual_seed_all(epseed)
    started = perf_counter()
    H, report, _rates, power, noise = competition.build_shared_radio(epseed, active_cells, device)
    clock = Phase4CohortConfig(injection_ttis=5, max_deadline_ttis=4, max_ack_delay_ttis=2)
    network, cells = make_critic_ready_world(epseed, active_cells, report, power, noise, clock, device, corrected=corrected)
    service_stop = clock.injection_ttis + (clock.max_deadline_ttis - 1 if corrected else 0)
    network.reset(initial_arrivals=cohort_flow(active_cells, packet_bytes))
    collector = RPhysicalTrajectoryCollector()
    frames = []
    sampled_mu_rbgs = 0
    sampled_user_rbg_assignments = 0
    sampled_stop_first_stage = 0
    decisions, transmissions = {}, {}
    for cid in range(21):
        decisions[cid], transmissions[cid] = competition.silent(cid, 0, device)
    warm = network.step(decisions=decisions, transmissions=transmissions, current_h_freq=H)
    assert warm.physical_tti == 0 and not warm.terminated
    collector.append(warm)

    for t in range(1, clock.total_ttis):
        decisions, transmissions = {}, {}
        for cid in range(21):
            decisions[cid], transmissions[cid] = competition.silent(cid, t, device)
        actor_records = {}
        prefixes = {}
        if t < service_stop:
            for cid in range(active_cells):
                state = network.states[cid]
                assert state.tti_index == t and state.tensors.report_tti == t-1
                state.require_training_ready()
                obs = from_phase4(
                    state.tensors, shortlist_with_required_retries(state, (0, 1))).to(device)
                trace = actor(obs, greedy=False)
                sampled_mu_rbgs += int(((trace.actions > 0).sum(0) > 1).sum())
                sampled_user_rbg_assignments += int((trace.actions > 0).sum())
                sampled_stop_first_stage += int((trace.actions[0] == 0).sum())
                bridged = bridge_r_action(
                    state=state, observation=obs, trace=trace,
                    reported_csi=report, local_to_global={u: 2*cid+u for u in (0, 1)},
                    serving_cell_index=cid, tx_power_w=power, noise_power_w=noise,
                    subcarriers_per_rbg=12,
                )
                record = RRecordedDecision.capture(
                    observation=obs, full_public=state.tensors, trace=trace,
                    forced_retry_ues=bridged.retried_local_ues)
                decisions[cid], transmissions[cid] = bridged.decision, bridged.transmission
                actor_records[cid] = record
                prefixes[cid] = 8
        frames.append(RPhysicalCriticFrame.capture(
            tti_index=t,
            cells={cid: network.states[cid].tensors for cid in range(21)},
            links=no_published_intercell_links(decision_tti=t),
            actors=actor_records,
        ))
        incoming = cohort_flow(active_cells, packet_bytes) if t in (1, 2, 3) else None
        tr = network.step(
            decisions=decisions, transmissions=transmissions, current_h_freq=H,
            next_arrivals=incoming, prefix_counts=prefixes)
        collector.append(tr, actors=actor_records)
        assert tr.physical_tti == t and tr.terminated == (t == clock.total_ttis-1)
        assert all(tr.cells[c].scheduled.scheduled_tb_count == 0
                   for c in range(active_cells, 21))

    rollout = collector.freeze(require_terminal=True)
    feedback = rollout.physical_feedback
    assert feedback.shape == (clock.total_ttis, 21, 44)
    assert rollout.actor_ttis == tuple(range(1, service_stop))
    assert len(frames) == clock.total_ttis-1

    offered = timely = failed = acks = nacks = 0
    for cid in range(21):
        closed = cells[cid].world.closed
        assert closed is not None and len(closed.costs) == 43
        actual = feedback[:, cid, :].sum(0)
        expected = torch.tensor((closed.reward, *closed.costs), dtype=actual.dtype)
        assert torch.allclose(actual, expected, atol=1e-9, rtol=1e-7)
        if cid < active_cells:
            tot = cells[cid].world.packet_world.totals()
            assert tot['offered_original_bytes'] == 8 * packet_bytes
            assert tot['pending_harq'] == 0 and tot['unresolved_original_bytes'] == 0
            assert tot['offered_original_bytes'] == tot['timely_original_bytes'] + tot['failed_original_bytes']
            offered += tot['offered_original_bytes']
            timely += tot['timely_original_bytes']
            failed += tot['failed_original_bytes']
            acks += tot['acks']
            nacks += tot['nacks']

    multipliers = RFrozenMultipliers.snapshot(torch.zeros(21, 43))
    prepared = evaluate_physical_critic(
        trajectory=rollout, frames=frames, critic=critic,
        frozen_multipliers=multipliers, physical_lambda=.95,
    )
    minibatch = prepare_physical_ppo_minibatch(
        trajectory=rollout, frames=frames, prepared=prepared,
    )
    assert minibatch.timeline == tuple(range(1, clock.total_ttis))
    assert minibatch.actor_presence[:service_stop-1,:active_cells].all()
    assert not minibatch.actor_presence[service_stop-1:].any()
    assert not minibatch.actor_presence[:,active_cells:].any()
    if minibatch.active_stage_count == 0:
        raise RuntimeError('All sampled actor decisions deterministic: no PPO training evidence')
    stats = {
        'seed': epseed, 'active_cells': active_cells,
        'ues_per_cell': 2, 'packet_bytes': packet_bytes,
        'physical_ttis': clock.total_ttis,
        'offered_original_bytes': offered,
        'timely_original_bytes': timely,
        'failed_original_bytes': failed,
        'delivery_fraction': timely / offered,
        'acks': acks, 'nacks': nacks,
        'actor_cell_ttis': int(minibatch.actor_presence.sum()),
        'sampled_mu_rbgs': sampled_mu_rbgs,
        'sampled_user_rbg_assignments': sampled_user_rbg_assignments,
        'sampled_stop_first_stage': sampled_stop_first_stage,
        'genuine_actor_stages': minibatch.active_stage_count,
        'collection_seconds': round(perf_counter()-started, 3),
    }
    del H, network, cells, report
    gc.collect()
    return minibatch, stats


def check_provenance(run_dir, *, active_cells, seed, parent):
    """Reject accidental resume across different training configurations."""
    info = dict(format='r-multicell-two-ue-stationary-v1', active_cells=active_cells,
                seed=seed, initial_checkpoint_sha256=competition.sha(parent))
    dest = run_dir / 'competitive_training_provenance.json'
    if dest.exists():
        if json.loads(dest.read_text()) != info:
            raise ValueError('Campaign provenance mismatch')
    else:
        if (run_dir / 'latest.pt').exists():
            raise RuntimeError('Existing checkpoint without verified provenance')
        run_dir.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(info, sort_keys=True, indent=2)+'\n')
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=2,
                        help='Target cumulative episodes (resume to extend)')
    parser.add_argument('--seed', type=int, default=20271190)
    parser.add_argument('--active-cells', type=int, choices=(2,3), default=3)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path,
                        default=Path.home()/'ORAN_PhaseVI_R_5E2_campaign/latest.pt')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Allocated CUDA device required')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.empty(1,device='cuda:0')
    run_dir = args.run_dir.expanduser().resolve()
    parent = args.init_checkpoint.expanduser().resolve()
    if not parent.is_file():
        raise FileNotFoundError(parent)
    provenance = check_provenance(run_dir, active_cells=args.active_cells,
                                  seed=args.seed, parent=parent)
    actor = RRelationalActor().to('cuda:0').eval()
    critic = RNetworkV64().to('cuda:0').eval()
    if not args.resume:
        frozen = torch.load(parent, map_location='cpu', weights_only=True)
        if frozen.get('format') != FORMAT or frozen.get('completed') != 30:
            raise ValueError('Expected the completed and frozen 30-episode 5E2 checkpoint')
        actor.load_state_dict(frozen['actor'], strict=True)
        critic.load_state_dict(frozen['critic'], strict=True)
    print('R_MULTIUSER_TRAINING_START', json.dumps(provenance, sort_keys=True), flush=True)
    print('R_MULTIUSER_GPU', torch.cuda.get_device_name(0), flush=True)

    def producer(a, c, episode, seed):
        with torch.no_grad():
            return produce_competitive_episode(a, c, episode, seed, args.active_cells)

    # This starts a NEW Adam optimizer for the changed competitive task.
    # Within the run, optimizer moments persist and a resume restores them.
    run_campaign(
        actor=actor, critic=critic, episode_producer=producer,
        run_dir=run_dir, episodes=args.episodes, seed=args.seed,
        actor_lr=1e-5, critic_lr=2e-5, resume=args.resume,
    )
    print('R_MULTIUSER_TRAINING_COMPLETE', args.episodes, flush=True)


if __name__ == '__main__':
    main()
