"""X experiment harness (scratch, non-fingerprinted): rich on-policy collection with per-UE ledger increments."""
import os, sys, json, time, copyreg, types
def _mp(d):
    return types.MappingProxyType(d)
copyreg.pickle(types.MappingProxyType, lambda m: (_mp, (dict(m),)))
from pathlib import Path
import xenv


def setup(root, memo=True):
    root = xenv.setup(root)
    if memo:
        import cirmemo
        cirmemo.install()
    return root


def ledger(world, c):
    ob = world.net.cells[c].world.objective
    return list(ob._offered_ue), list(ob._timely_ue), list(ob._failed_class)


RADIO_STATE = ('report_key', 'report', 'rates', 'valid')


def snapshot_world(world):
    """Deep copy of a TemporalWorld that shares the (deterministic, expensive) radio object. The radio's published
    report is world-time state read directly by policy_step, so it is saved here and restored by restore_world."""
    import copy
    r = world.radio
    saved = {k: (getattr(r, k).clone() if hasattr(getattr(r, k), 'clone') else getattr(r, k)) for k in RADIO_STATE}
    return copy.deepcopy(world, memo={id(r): r}), saved


def restore_world(snap):
    import copy
    world, saved = snap
    w = copy.deepcopy(world, memo={id(world.radio): world.radio})
    for k, v in saved.items():
        setattr(w.radio, k, v.clone() if hasattr(v, 'clone') else v)
    return w


def collect_rich(actor, protocol, *, layout_seed, cohort_seed, prices, version=0, device='cpu', greedy=False,
                 policy_seed=None, keep_worlds=()):
    import torch, copy
    from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
    from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTrajectoryCollector
    from oran_scheduler.rl.portfolio.network_models import capture_public_frame
    from oran_scheduler.rl.portfolio.physical_returns import completed_cohort_targets, assert_original_packet_reward_reconciles
    A = protocol.active_cells; U = protocol.users
    with torch.no_grad():
        world = TemporalWorld(protocol, layout_seed=layout_seed, cohort_seed=cohort_seed, prices=prices, version=version, device=device)
        col = PortfolioPhysicalTrajectoryCollector('X'); frames = []; assigned = 0
        T = protocol.total
        offered = torch.zeros(T, A, 40, dtype=torch.long); timely = torch.zeros(T, A, 40, dtype=torch.long)
        failed = torch.zeros(T, A, 3, dtype=torch.long); incidence = torch.zeros(T, A, 18, 40, dtype=torch.bool)
        prev = {c: ledger(world, c) for c in range(A)}
        worlds = {}
        for t in range(T):
            if t in keep_worlds:
                worlds[t] = snapshot_world(world)
            frames.append(capture_public_frame(world.net.states))
            tr, decisions, snaps = world.policy_step('X', actor, greedy=greedy, record=True, policy_seed=policy_seed)
            col.append(tr, actors=snaps)
            for c in range(A):
                d = decisions[c]
                slots = d.allocation.candidate_by_user_slot
                q = list(d.queue_ue_by_candidate)
                for s in range(slots.shape[0]):
                    for b in range(18):
                        k = int(slots[s, b])
                        if k >= 0:
                            incidence[t, c, b, q[k]] = True
                cur = ledger(world, c)
                offered[t, c] = torch.tensor(cur[0]) - torch.tensor(prev[c][0])
                timely[t, c] = torch.tensor(cur[1]) - torch.tensor(prev[c][1])
                failed[t, c] = torch.tensor(cur[2]) - torch.tensor(prev[c][2])
                prev[c] = cur
            assigned += sum(int((d.allocation.candidate_by_user_slot >= 0).sum()) for d in decisions.values())
        closed = [world.net.cells[c].world.closed for c in range(21)]
        off, tim, fail = [sum(getattr(x, k) for x in closed) for k in ('offered_bytes', 'timely_bytes', 'failed_bytes')]
        traj = col.freeze()
        assert_original_packet_reward_reconciles(completed_cohort_targets(traj, prices), tim)
    row = dict(offered_bytes=off, timely_bytes=tim, failed_bytes=fail, scheduled_user_rbg_assignments=assigned)
    extras = dict(offered=offered, timely=timely, failed=failed, incidence=incidence,
                  timely_by_ue_closed=[list(closed[c].timely_by_ue) for c in range(A)])
    return row, traj, tuple(frames), extras, worlds


def upgrade_legacy(traj):
    """Cohorts pickled before the band_logps / ue_feedback fields existed: add the missing (None) attributes so that the
    current dataclass-field copy in snapshot replay works. Values are not invented: None means 'not recorded'."""
    for rec in traj.records:
        if not hasattr(rec, 'ue_feedback'):
            object.__setattr__(rec, 'ue_feedback', None)
        for snap in rec.actors.values():
            tr = snap.native_trace
            for name in ('band_logps', 'band_entropies'):
                if not hasattr(tr, name):
                    object.__setattr__(tr, name, None)
    return traj
