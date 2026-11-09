"""Architecture R Slice 5E1: first actor+critic real-physical PPO update.

One active cell; 20 silent cells; three 8-byte offers (TTIs 0, 2, 3).
Stationary H, reports published at t-1, real ACK/HARQ and packet closure.
This additionally records 21 full-pool pre-action PUBLIC radio observations at
TTIs 1..9 and evaluates a FROZEN randomly initialized network value critic.
TTI 0 costs from initial packet offers are retained in the full ledger but
excluded from actor-learning targets because they precede any actor decision.
Require zero pre-action reward and no TTI-0 actor decision.
All-invalid intercell link masks mean no measurements were published; they are
NOT fabricated zero-interference observations. No PPO update or learning.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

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
    from oran_scheduler.rl.phase6_r_physical_trajectory import (
        RPhysicalTrajectoryCollector, RRecordedDecision,
    )
    from oran_scheduler.rl.phase6_r_physical_values import (
        RPhysicalCriticFrame, no_published_intercell_links, evaluate_physical_critic,
    )
    from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
    from oran_scheduler.rl.phase6_r_prefix_ppo import RFrozenMultipliers
    from oran_scheduler.rl.phase6_r_physical_minibatch import (
        prepare_physical_ppo_minibatch, replay_physical_ppo_dry_run,
    )
    from oran_scheduler.rl.phase6_r_physical_update import (
        update_once_from_physical_minibatch,
    )
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.phase4_coupled_phy import SilentCell, decode_coupled_frozen_plans
    from oran_scheduler.simulator.service_aware_nr_grants import NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.schedulers.allocation import CellAllocation

    # Explicit first CUDA allocation before resetting CUDA allocator statistics.
    torch.cuda.set_device(0)
    probe = torch.empty(1, device=device)
    torch.cuda.synchronize(0)
    del probe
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
            def provider(public, physical_cell=cell):
                t = public.tti_index
                if not 1 <= t < clock.total_ttis:
                    return None
                # Static-channel acceptance: only the arrived TTI-(t-1)
                # report is available to the public-value critic.
                return svd_report_to_radio(
                    report=report,
                    local_to_global={0: physical_cell},
                    admitted_ues=(0,), report_tti=t-1, decision_tti=t,
                    power_per_subcarrier_w=power,
                    noise_per_subcarrier_w=noise,
                )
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

        collector = RPhysicalTrajectoryCollector()
        critic_frames = []  # Pre-PHY all-cell public frames, TTIs 1..9.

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
        collector.append(warm)   # Warmup is a real physical step, not an actor step.
        print('R_SLICE5D1_CAUSAL_WARMUP_RECORDED_PASS', flush=True)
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
            # Snapshot ONLY arrived public features and the sampled policy trace.
            # No hidden H, decoder outcomes, or future ACKs enter this snapshot.
            policy_record = RRecordedDecision.capture(
                observation=obs, full_public=state.tensors, trace=trace,
                forced_retry_ues=bridged.retried_local_ues,
            )
            assert len(bridged.transmission.bands) >= 1
            critic_frames.append(RPhysicalCriticFrame.capture(
                tti_index=t,
                cells={cid: network.states[cid].tensors for cid in range(21)},
                links=no_published_intercell_links(decision_tti=t),
                actors={0: policy_record},
            ))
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
            collector.append(tr, actors={0: policy_record})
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
            print('R_SLICE5D1_ACTION_RECORDED_PASS',
                  json.dumps(detail, sort_keys=True), flush=True)
        assert [x['tti'] for x in actions_taken] == [1, 2, 3]
        assert [x['report_tti'] for x in actions_taken] == [0, 1, 2]
        print('R_SLICE5D1_THREE_ACTOR_TTIS_PASS', flush=True)

        for t in range(4, clock.total_ttis):
            critic_frames.append(RPhysicalCriticFrame.capture(
                tti_index=t,
                cells={cid: network.states[cid].tensors for cid in range(21)},
                links=no_published_intercell_links(decision_tti=t),
            ))
            decisions, transmissions = silence(t)
            tr = network.step(decisions=decisions, transmissions=transmissions,
                              current_h_freq=H_current)
            assert tr.physical_tti == t
            collector.append(tr)  # Preserve late ACKs and terminal failures.
            for cid in range(21):
                rewards[cid] += tr.cells[cid].reward
        assert tr.terminated
        rollout = collector.freeze(require_terminal=True)
        feedback = rollout.physical_feedback
        assert feedback.shape == (clock.total_ttis, 21, 44)
        assert rollout.actor_ttis == (1, 2, 3)
        assert len(critic_frames) == clock.total_ttis - 1
        assert [f.tti_index for f in critic_frames] == list(range(1, clock.total_ttis))
        assert set(critic_frames[0].actors) == {0}
        assert not critic_frames[-1].actors
        assert not rollout.at(0).actors, 'TTI 0 must have no actor decision'
        assert not feedback[0, :, 0].any(), (
            'TTI 0 has reward; cannot omit it from actor-learning targets'
        )
        # The initial offer creates REAL cost before the first actor action.
        # Preserve this record and its contribution to the closed ledger;
        # never attribute the pre-decision cost to a TTI-1 policy action.
        print('R_SLICE5D2A_PREDECISION_COSTS_PRESERVED_PASS',
              {'tti0_reward_sum': float(feedback[0, :, 0].sum()),
               'tti0_cost_sum': float(feedback[0, :, 1:].sum()),
               'tti0_nonzero_cost_count': int(torch.count_nonzero(feedback[0, :, 1:]))},
              flush=True)
        print('R_SLICE5D2A_ALL_21_PUBLIC_FRAMES_PASS',
              {'value_ttis': [f.tti_index for f in critic_frames],
               'public_cells_per_tti': 21, 'missing_intercell_links_masked': True},
              flush=True)
        assert rollout.actor_presence[:, 0].tolist() == (
            [False, True, True, True] + [False] * (clock.total_ttis - 4)
        )
        assert not rollout.actor_presence[:, 1:].any()
        assert feedback[:, 0, 0].sum().item() > 0
        # Later physical rewards are NOT dropped merely because actor has stopped.
        for c in range(21):
            closed = cells[c].world.closed
            assert closed is not None
            observed = feedback[:, c, :].sum(0)
            expected = torch.tensor((closed.reward, *closed.costs),
                                    dtype=observed.dtype)
            assert torch.allclose(observed, expected, atol=1e-9, rtol=1e-7), (
                'Public physical feedback does not reconcile with the closed '
                f'cohort ledger for cell {c}'
            )
        print('R_SLICE5D1_FULL_PHYSICAL_CLOCK_AND_43_COSTS_PASS',
              json.dumps({'recorded_physical_ttis': len(rollout.records),
                          'actor_ttis': rollout.actor_ttis,
                          'feedback_shape': list(feedback.shape),
                          'nonzero_reward_ttis':
                          [i for i in range(len(rollout.records))
                           if feedback[i, 0, 0].item() != 0]},
                         sort_keys=True), flush=True)
        # Exact PPO likelihood replay, using the same actor, old public report
        # and original sampled actions; no weights are updated.
        for t in rollout.actor_ttis:
            saved = rollout.at(t).actors[0]
            assert saved.observation.tti_index == t
            assert saved.full_public.report_tti == t - 1
            regenerated = actor.rollout(
                saved.observation.to(device),
                actions=saved.actions.to(device),
            )
            assert torch.equal(regenerated.legal_masks.cpu(), saved.legal_masks)
            assert torch.allclose(regenerated.stage_logp.cpu(),
                                  saved.old_stage_logp, atol=1e-4, rtol=1e-5)
            assert torch.equal(
                regenerated.legal_masks[:, :, 1:].any(dim=(1,2)).cpu(),
                saved.genuine,
            )
        print('R_SLICE5D1_ACTOR_LIKELIHOOD_REPLAY_PASS', flush=True)
        totals = cells[0].world.packet_world.totals()
        print('R_SLICE5D1_PACKET_TOTALS',
              json.dumps(totals, sort_keys=True), flush=True)
        print('R_SLICE5D1_PACKET_EVENTS',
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
        print('R_SLICE5D1_PHYSICAL_LEDGER_RECONCILED_PASS',
              {c: {'timely_bytes': cells[c].world.closed.timely_bytes,
                   'failed_bytes': cells[c].world.closed.failed_bytes}
               for c in (0,)}, flush=True)

        # Diagnostic critic is FROZEN (random initialization). This checks
        # time alignment and actual forward execution, NOT predictive quality.
        critic = RNetworkV64().to(device).eval()
        multipliers = RFrozenMultipliers.snapshot(torch.zeros(21, 43))
        prepared = evaluate_physical_critic(
            trajectory=rollout, frames=critic_frames, critic=critic,
            frozen_multipliers=multipliers, physical_lambda=.95,
        )
        assert prepared.physical_ttis == tuple(range(1, clock.total_ttis))
        assert prepared.temporal.physical_feedback.shape == (clock.total_ttis-1, 21, 44)
        assert prepared.frozen_values.shape == (clock.total_ttis-1, 9, 21, 44)
        assert prepared.old_logp.shape == (clock.total_ttis-1, 8, 21)
        assert prepared.genuine.shape == (clock.total_ttis-1, 8, 21)
        assert prepared.temporal.physical_feedback[3,0,0].item() > 0, (
            'Delayed ACK at physical TTI 4 must remain in the GAE')
        assert not prepared.genuine[3:].any(), 'Drain TTIs cannot contain PPO actions'
        assert not prepared.genuine[:,:,1:].any(), 'Silent cells are not PPO actors'
        assert not prepared.frozen_values.requires_grad
        assert not prepared.temporal.returns.requires_grad
        assert torch.isfinite(prepared.scalar_advantages).all()
        print('R_SLICE5D2A_FROZEN_21_CELL_CRITIC_PASS',
              {'critic_shape':list(prepared.frozen_values.shape),
               'value_ttis':list(prepared.physical_ttis),
               'masked_padding':int((~prepared.value_valid).sum())}, flush=True)
        print('R_SLICE5D2A_PHYSICAL_TIME_GAE_PASS',
              {'advantages_shape':list(prepared.temporal.advantages.shape),
               'actor_mask_ttis':[1+i for i in range(len(prepared.physical_ttis))
                                  if bool(prepared.genuine[i].any())],
               'ack_reward_at_tti4':float(prepared.temporal.physical_feedback[3,0,0]),
               'optimizer_updates':0}, flush=True)

        # Full physical-TTI PPO denominator: warmup excluded; drain retained.
        # No absent action can become a synthetic actor policy sample.
        minibatch = prepare_physical_ppo_minibatch(
            trajectory=rollout, frames=critic_frames, prepared=prepared,
        )
        assert minibatch.timeline == tuple(range(1, clock.total_ttis))
        assert minibatch.actor_presence[:, 0].tolist() == [True] * 3 + [False] * 6
        assert not minibatch.actor_presence[:, 1:].any()
        assert not minibatch.genuine[3:].any()
        assert not minibatch.genuine[:, :, 1:].any()
        assert minibatch.feedback[3, 0, 0] > 0, 'Late ACK was discarded'
        print('R_SLICE5D2B_MINIBATCH_CAUSAL_MASKS_PASS', {
            'physical_ttis': list(minibatch.timeline),
            'active_actor_stages': minibatch.active_stage_count,
            'actor_presence': [1 + i for i in range(len(minibatch.timeline))
                               if bool(minibatch.actor_presence[i].any())],
            'late_ack_tti4': float(minibatch.feedback[3,0,0]),
        }, flush=True)

        # For the dry run, enable gradients ONLY for replay, never optimization.
        # Parameter values must be bitwise unchanged afterward.
        old_actor = {k: v.detach().clone() for k,v in actor.state_dict().items()}
        old_critic = {k: v.detach().clone() for k,v in critic.state_dict().items()}
        actor.zero_grad(set_to_none=True)
        with torch.enable_grad():
            dry = replay_physical_ppo_dry_run(actor=actor, minibatch=minibatch)
            (dry.policy.policy_loss - dry.policy.entropy_bonus).backward()
        gradients = [p.grad for p in actor.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert sum(float(g.abs().sum()) for g in gradients) > 0., (
            'Actor has no gradient from real physical-time PPO losses'
        )
        assert not dry.policy.early_stop
        assert abs(float(dry.policy.approx_kl_per_cell)) < 1e-5
        assert abs(float(dry.policy.clipped_fraction)) < 1e-6
        assert all(torch.equal(v, old_actor[k]) for k,v in actor.state_dict().items())
        assert all(torch.equal(v, old_critic[k]) for k,v in critic.state_dict().items())
        print('R_SLICE5D2B_EXACT_POLICY_REPLAY_AND_GRADIENT_PASS', {
            'replayed_actor_cell_ttis': dry.replayed_actor_cells,
            'policy_loss': float(dry.policy.policy_loss.detach()),
            'entropy_bonus': float(dry.policy.entropy_bonus.detach()),
            'reference_value_loss': float(dry.reference_value_loss),
            'approx_kl_per_cell': float(dry.policy.approx_kl_per_cell),
            'clipped_fraction': float(dry.policy.clipped_fraction),
            'parameter_updates': 0,
        }, flush=True)
        print('R_SLICE5D2B_REAL_PHYSICAL_PPO_DRY_RUN_GPU_ACCEPTANCE_PASS', flush=True)

    # New code starts AFTER the no_grad physical rollout and 5D2B dry run.
    # One actual actor update plus one centralized critic update, all 81
    # physical-TTI/prefix-state targets included with streaming backprop.
    summary = update_once_from_physical_minibatch(
        actor=actor, critic=critic, minibatch=minibatch,
        actor_lr=1e-5, critic_lr=2e-5, grad_clip=.5,
    )
    assert summary.physical_ttis == clock.total_ttis - 1
    assert summary.critic_stage_forwards == (clock.total_ttis - 1) * 9
    assert summary.genuine_stages == minibatch.active_stage_count
    assert summary.actor_changed_tensors > 0 and summary.critic_changed_tensors > 0
    assert summary.post_update_kl_per_cell <= .02
    print('R_SLICE5E1_REAL_PHYSICAL_ACTOR_CRITIC_UPDATE_PASS',
          json.dumps({
              'actor_loss_before':summary.actor_loss_before,
              'critic_loss_before':summary.critic_loss_before,
              'entropy_bonus_before':summary.entropy_bonus_before,
              'actor_gradient_norm':summary.actor_gradient_norm,
              'critic_gradient_norm':summary.critic_gradient_norm,
              'actor_changed_tensors':summary.actor_changed_tensors,
              'critic_changed_tensors':summary.critic_changed_tensors,
              'post_update_kl_per_cell':summary.post_update_kl_per_cell,
              'clipped_fraction_after':summary.clipped_fraction_after,
              'max_actor_stage_logp_change':summary.max_actor_stage_logp_change,
              'critic_stage_forwards':summary.critic_stage_forwards,
              'optimizer_updates':{'actor':1,'critic':1},
              'update_seconds':round(summary.seconds,3),
          }, sort_keys=True), flush=True)

    # Persist the actually updated weights, not merely loss diagnostics.
    # A separate continuous-training run will own persistent Adam state.
    checkpoint = Path.home() / 'ORAN_PhaseVI_R_5E1_first_update.pt'
    if checkpoint.exists():
        raise FileExistsError(f'Refusing to overwrite existing checkpoint: {checkpoint}')
    temporary = checkpoint.with_suffix('.pt.tmp')
    torch.save({
        'stage': 'architecture-R-first-real-physical-ppo-update',
        'actor': {k: v.detach().cpu() for k,v in actor.state_dict().items()},
        'critic': {k: v.detach().cpu() for k,v in critic.state_dict().items()},
        'actor_lr': 1e-5, 'critic_lr': 2e-5,
        'optimizer_steps': {'actor': 1, 'critic': 1},
        'physical_ttis': summary.physical_ttis,
        'critic_stage_forwards': summary.critic_stage_forwards,
        'post_update_kl_per_cell': summary.post_update_kl_per_cell,
    }, temporary)
    temporary.replace(checkpoint)
    print('R_SLICE5E1_WEIGHT_CHECKPOINT_SAVED_PASS',
          {'path':str(checkpoint),'bytes':checkpoint.stat().st_size}, flush=True)

    torch.cuda.synchronize(0)
    print('R_SLICE5D1_METRICS', json.dumps({
        'device':device, 'active_R_cells':1,
        'declared_cells':21, 'actor_action_ttis':3,
        'total_physical_ttis_including_drain':clock.total_ttis,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
        'elapsed_seconds':round(time.perf_counter()-start,3),
        'rollout_generated_before_learning':True, 'ppo_updates':1, 'critic_forward_passes':(clock.total_ttis-1)*9*2, 'recorded_physical_ttis':clock.total_ttis,
        'report_ttis':[0,1,2],'action_and_decode_ttis':[1,2,3],
    }, sort_keys=True), flush=True)
    print('R_SLICE5D2B_MINIBATCH_GPU_ACCEPTANCE_PASS',flush=True)
    print('R_SLICE5E1_REAL_PHYSICAL_PPO_UPDATE_GPU_ACCEPTANCE_PASS',flush=True)

if __name__ == '__main__':
    main()
