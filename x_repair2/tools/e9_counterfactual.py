"""E9: matched physical counterfactuals with common random numbers (CRN) for single X decisions.

For a cohort of the canonical initial actor (native seeds, same layout as E6), the world is copied before TTI t. In the
copy, cell c's actions at t are replaced by a variant; every later decision follows the same sampled policy with the
same generator seeds; channels, arrivals and per-(cell,TTI) link-abstraction RNG are identical. The cohort is run to its
end and per-UE ledgers are compared with the factual replay (which must reproduce the original run exactly).

Variants (cell c, TTI t):
  factual                 the recorded goal/bundle/residual actions (identity check)
  band_drop_<b>           STOP instead of the LAST UE added on band b (ends allocation on b one UE earlier)
  band_add_<b>            add one more UE (the highest PF-ranked legal candidate) on a band where the policy chose STOP
  goal_instead_of_stop    round-0 goal STOP replaced by the actor's most probable goal and bundle; residual resampled
                          with the same generator (CRN completion)
"""
import sys, json, time, copy
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1])
import torch, xenv
from pathlib import Path
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController

OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
KS = [int(x) for x in sys.argv[3].split(',')]; TS = [int(x) for x in sys.argv[4].split(',')]
NB = int(sys.argv[5]) if len(sys.argv) > 5 else 3
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg); actor = learner.actor.eval()
duals = WServiceDualController(); p = xenv.protocol(cfg); seed = cfg['seed']; A = p.active_cells; T = p.total


class Forcing:
    """Replace one cell's X actions at one TTI; every other call is the unmodified actor."""
    def __init__(self, actor):
        self.actor = actor; self.plan = None; self.calls = 0
    def install(self):
        a = self.actor; me = self
        def fwd(obs, aux, **kw):
            idx = me.calls; me.calls += 1
            if me.plan is not None and idx == me.plan['cell']:
                kw = dict(kw); kw.update({k: v for k, v in me.plan['actions'].items() if v is not None})
            return XCompletionBundleActor.rollout(a, obs, aux, **kw)
        a.forward = fwd
    def step(self, world, plan=None):
        self.plan = plan; self.calls = 0
        try:
            return world.policy_step('X', self.actor, greedy=False, record=False)
        finally:
            self.plan = None


def run_from(world, forcing, t0, plan):
    """Continue a world copy from TTI t0 to the end; returns per-TTI per-cell per-UE timely bytes and failures."""
    w = xh.restore_world(world)
    prev = {c: xh.ledger(w, c) for c in range(A)}
    timely = torch.zeros(T, A, 40, dtype=torch.long); failed = torch.zeros(T, A, 3, dtype=torch.long); alloc = None
    for t in range(t0, T):
        tr, dec, _ = forcing.step(w, plan if t == t0 else None)
        if t == t0:
            alloc = {c: dec[c].allocation.candidate_by_user_slot.clone() for c in range(A)}
        for c in range(A):
            cur = xh.ledger(w, c)
            timely[t, c] = torch.tensor(cur[1]) - torch.tensor(prev[c][1])
            failed[t, c] = torch.tensor(cur[2]) - torch.tensor(prev[c][2]); prev[c] = cur
    return timely, failed, alloc


@torch.no_grad()
def top_goal(actor, snap):
    """Most probable non-STOP goal at round 0 and its most probable bundle (actor's own preference)."""
    obs, aux = snap.observation, snap.x_aux
    # Use the head's round-0 categorical directly via a teacher-forced probe over legal goals.
    mask = snap.native_trace.goal_masks[0]
    cands = [g for g in range(1, 41) if bool(mask[g])]
    scores = []
    for g in cands:
        try:
            live = actor.rollout(obs, aux, goal_actions=torch.tensor([g, 0, 0, 0]), greedy=True)
            scores.append((float(live.component_logps[0]), g, int(live.bundle_actions[0])))
        except ValueError:
            continue
    if not scores:
        return None
    lp, g, b = max(scores)
    return g, b, lp


forcing = Forcing(actor); forcing.install()
results = []
for k in KS:
    cs = seed + 1009 * k
    t_start = time.time()
    row, traj, frames, extras, worlds = xh.collect_rich(actor, p, layout_seed=seed, cohort_seed=cs, prices=duals.snapshot(),
                                                         keep_worlds=set(TS))
    print('E9 cohort', k, row, round(time.time() - t_start), flush=True)
    for t in TS:
        rec = traj.records[t]
        for c in range(A):
            snap = rec.actors.get(c)
            if snap is None:
                continue
            tr = snap.native_trace
            res_actions = tr.actions.clone(); goals = tr.goal_actions.clone(); bundles = tr.bundle_actions.clone()
            fact = dict(goal_actions=goals, bundle_actions=bundles, residual_actions=res_actions)
            base_t, base_f, base_alloc = run_from(worlds[t], forcing, t, dict(cell=c, actions=fact))
            identical = bool(torch.equal(base_t[t:], extras['timely'][t:]) and torch.equal(base_f[t:], extras['failed'][t:]))
            variants = []
            legal = tr.legal_masks  # [8,18,11]
            last = {}
            for b in range(18):
                st = [s for s in range(8) if int(res_actions[s, b]) > 0]
                if st:
                    last[b] = st[-1]
            drop_bands = sorted(last)[:: max(1, len(last) // NB)][:NB]
            for b in drop_bands:
                ra = res_actions.clone(); s = last[b]; ue = snap.observation.candidate_ids[int(ra[s, b]) - 1]
                ra[s:, b] = 0
                variants.append((f'band_drop_{b}', dict(goal_actions=goals, bundle_actions=bundles, residual_actions=ra),
                                 dict(kind='band_drop', band=b, stage=s, ue=ue)))
            add_bands = [b for b in range(18) for s in range(8) if int(res_actions[s, b]) == 0 and bool(legal[s, b, 1:].any())
                         and (s == 0 or int(res_actions[s - 1, b]) > 0)][:NB]
            for b in add_bands:
                s = next(s for s in range(8) if int(res_actions[s, b]) == 0)
                ra = res_actions.clone()
                choices = [i for i in range(1, 11) if bool(legal[s, b, i])]
                ra[s, b] = choices[0]
                if s + 1 < 8:
                    ra[s + 1:, b] = 0
                ue = snap.observation.candidate_ids[choices[0] - 1]
                variants.append((f'band_add_{b}', dict(goal_actions=goals, bundle_actions=bundles, residual_actions=ra),
                                 dict(kind='band_add', band=b, stage=s, ue=ue)))
            if int(goals[0]) == 0 and bool(snap.genuine[0]):
                tg = top_goal(actor, snap)
                if tg is not None:
                    g, bnd, lp = tg
                    variants.append(('goal_instead_of_stop', dict(goal_actions=torch.tensor([g, 0, 0, 0]),
                                     bundle_actions=torch.tensor([bnd, -1, -1, -1]), residual_actions=None),
                                     dict(kind='goal_instead_of_stop', goal=g, bundle=bnd, ue=snap.observation.candidate_ids[(g - 1) // 4], goal_logp=lp)))
            for name, acts, meta in variants:
                try:
                    vt, vf, valloc = run_from(worlds[t], forcing, t, dict(cell=c, actions=acts))
                except ValueError as exc:
                    results.append(dict(k=k, t=t, c=c, variant=name, error=str(exc)[:200])); continue
                d_timely = (vt - base_t).double(); d_fail = (vf - base_f).double()
                ue = meta.get('ue', -1)
                results.append(dict(k=k, t=t, c=c, variant=name, meta=meta, factual_identical=identical,
                    d_cell_timely_bytes=float(d_timely[:, c].sum()), d_other_cell_timely_bytes=float(d_timely[:, 1 - c].sum()),
                    d_cell_failed_bytes=float(d_fail[:, c].sum()),
                    d_ue_timely_bytes=float(d_timely[:, c, ue].sum()) if ue >= 0 else None,
                    d_immediate_cell_timely_bytes=float(d_timely[t + 1, c].sum()) if t + 1 < T else 0.,
                    d_by_tti=[float(x) for x in d_timely[:, c].sum(-1)],
                    factual_cell_timely_bytes=float(base_t[:, c].sum()),
                    assignments_delta=int((valloc[c] >= 0).sum() - (base_alloc[c] >= 0).sum())))
                r = results[-1]
                print('E9', k, t, c, name, 'Dcell', r['d_cell_timely_bytes'], 'Dother', r['d_other_cell_timely_bytes'],
                      'Due', r['d_ue_timely_bytes'], 'id', identical, flush=True)
            (OUT / 'e9.json').write_text(json.dumps(results, indent=1))
print('E9 done', len(results))
