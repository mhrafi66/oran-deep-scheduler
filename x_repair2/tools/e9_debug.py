import sys, copy
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1])
import torch, xenv
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg); actor = learner.actor.eval()
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
duals = WServiceDualController(); p = xenv.protocol(cfg); seed = cfg['seed']; A = 2; T = p.total
p.__class__  # noqa
import dataclasses
pp = dataclasses.replace(p) if dataclasses.is_dataclass(p) else p
row, traj, frames, extras, worlds = xh.collect_rich(actor, p, layout_seed=seed, cohort_seed=seed, prices=duals.snapshot(), keep_worlds={1, 3})
print('orig timely by t', extras['timely'].sum((1, 2)).tolist())
for t0 in (1, 3):
    for rec in (False, True):
        w = xh.restore_world(worlds[t0])
        prev = {c: xh.ledger(w, c) for c in range(A)}; tim = []
        allocs = []
        with torch.no_grad():
            for t in range(t0, T):
                tr, dec, _ = w.policy_step('X', actor, greedy=False, record=rec)
                allocs.append(int(sum((dec[c].allocation.candidate_by_user_slot >= 0).sum() for c in range(A))))
                tt = 0
                for c in range(A):
                    cur = xh.ledger(w, c); tt += sum(cur[1]) - sum(prev[c][1]); prev[c] = cur
                tim.append(tt)
        print('replay from', t0, 'record', rec, 'timely', tim, 'allocs', allocs[:4], flush=True)
print('orig allocs', [int(extras['incidence'][t].sum()) for t in range(T)][:6])
