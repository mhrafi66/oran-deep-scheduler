"""collect_temporal with an explicit behavior-sampling seed (world, traffic, radio and decode RNG unchanged)."""
import torch

@torch.no_grad()
def collect(actor, protocol, *, layout_seed, cohort_seed, prices, device='cpu', greedy=False, frames=True, policy_seed=None):
    from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
    from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTrajectoryCollector
    from oran_scheduler.rl.portfolio.network_models import capture_public_frame
    from oran_scheduler.rl.portfolio.physical_returns import completed_cohort_targets, assert_original_packet_reward_reconciles
    world = TemporalWorld(protocol, layout_seed=layout_seed, cohort_seed=cohort_seed, prices=prices, version=0, device=device)
    collector = PortfolioPhysicalTrajectoryCollector('X'); values = []; assigned = 0
    for t in range(protocol.total):
        if frames:
            values.append(capture_public_frame(world.net.states))
        tr, decisions, snaps = world.policy_step('X', actor, greedy=greedy, record=True, policy_seed=policy_seed)
        collector.append(tr, actors=snaps)
        assigned += sum(int((d.allocation.candidate_by_user_slot >= 0).sum()) for d in decisions.values())
    closed = [world.net.cells[c].world.closed for c in range(21)]
    offered, timely, failed = [sum(getattr(x, k) for x in closed) for k in ('offered_bytes', 'timely_bytes', 'failed_bytes')]
    traj = collector.freeze()
    targets = completed_cohort_targets(traj, prices)
    assert_original_packet_reward_reconciles(targets, timely)
    row = dict(offered_bytes=offered, timely_bytes=timely, failed_bytes=failed, scheduled_user_rbg_assignments=assigned)
    return row, traj, tuple(values)
