"""Instrumented greedy X construction on fixed public inputs: goal / bundle / residual STOP margins.

`probe(actor, panel)` runs the native greedy construction on each (observation, aux) pair and records, for every
genuine categorical call, the STOP (or SKIP) logit minus the best legal alternative: goal calls (STOP vs 40 goals),
bundle calls (SKIP vs proposals) and residual band calls (STOP vs legal UEs). Forced/no-UE bands are excluded.
`build_panel(...)` records the public inputs of one greedy rollout of a given actor on a given seed."""
import contextlib, torch

class Recorder:
    def __init__(self): self.calls = []

@contextlib.contextmanager
def recording():
    import oran_scheduler.rl.portfolio.x_actor as xa
    import oran_scheduler.rl.portfolio.x_bundles as xb
    from oran_scheduler.rl.portfolio.common import masked_choice as base
    rec = Recorder()
    def wrapped(logits, legal, action=None, **kw):
        out = base(logits, legal, action, **kw)
        rec.calls.append((logits.detach().clone(), legal.clone(), out[0].detach().clone()))
        return out
    xa.masked_choice, xb.masked_choice = wrapped, wrapped
    try:
        yield rec
    finally:
        xa.masked_choice, xb.masked_choice = base, base

def classify(calls):
    """Split recorded categorical calls into goal / bundle / residual decisions with STOP margins."""
    rows = []; goal_round = 0; stage = 0
    for logits, legal, chosen in calls:
        if logits.ndim == 2:                       # residual stage [18, 11]
            for b in range(logits.shape[0]):
                lg = legal[b]
                if not bool(lg[0]) or not bool(lg[1:].any()):
                    continue                       # forced / no UE: not genuine
                best = float(logits[b, 1:][lg[1:]].max())
                rows.append(dict(kind='residual', stage=stage, band=b, margin=float(logits[b, 0]) - best,
                                 stop=int(chosen[b]) == 0))
            stage += 1
        elif logits.shape[0] == 41:                # goal round: STOP + 40 goals
            if bool(legal[1:].any()):
                best = float(logits[1:][legal[1:]].max())
                rows.append(dict(kind='goal', stage=goal_round, band=-1, margin=float(logits[0]) - best,
                                 stop=int(chosen) == 0))
            goal_round += 1
        else:                                      # bundle: SKIP + proposals
            if logits.shape[0] > 1:
                best = float(logits[1:].max())
                rows.append(dict(kind='bundle', stage=goal_round - 1, band=-1, margin=float(logits[0]) - best,
                                 stop=int(chosen) == 0))
    return rows

@torch.no_grad()
def probe(actor, panel):
    """panel: list of (obs, aux). Greedy construction per state; returns per-state rows and totals."""
    actor.eval(); out = []
    for i, (obs, aux) in enumerate(panel):
        with recording() as rec:
            trace = actor(obs, aux, greedy=True)
        rows = classify(rec.calls)
        assigned = int((trace.allocation.candidate_by_user_slot >= 0).sum())
        out.append(dict(state=i, assignments=assigned, decisions=rows,
                        goal_actions=trace.goal_actions.tolist()))
    return out

def summarize(result):
    import statistics as st
    rows = [r for s in result for r in s['decisions']]
    def agg(kind):
        rs = [r for r in rows if r['kind'] == kind]
        if not rs: return dict(n=0)
        m = [r['margin'] for r in rs]
        return dict(n=len(rs), stop=sum(r['stop'] for r in rs), mean_margin=st.mean(m), median_margin=st.median(m),
                    min_abs_margin=min(abs(x) for x in m), frac_abs_lt_0p01=sum(abs(x) < .01 for x in m) / len(m))
    return dict(assignments=sum(s['assignments'] for s in result),
                states_with_service=sum(s['assignments'] > 0 for s in result),
                goal=agg('goal'), bundle=agg('bundle'), residual=agg('residual'))


def build_panel(source_root, actor, *, seed, device='cpu', config='temporal/X.json'):
    """Public (observation, aux) inputs of a greedy rollout of `actor` on `seed` (native evaluation protocol)."""
    import json
    from pathlib import Path
    from oran_scheduler.rl.portfolio.campaign_contract import validate_config
    from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    cfg = validate_config(json.loads((Path(source_root) / 'configs' / config).read_text()))
    row, traj = collect_temporal('X', actor.eval(), TemporalProtocol(**cfg['temporal']), layout_seed=seed, cohort_seed=seed,
                                 prices=torch.full((21, 43), .1, dtype=torch.float64), device=device, greedy=True)
    panel = [(s.observation, s.x_aux) for r in traj.records for c, s in sorted(r.actors.items())]
    keys = [(r.tti_index, c) for r in traj.records for c, s in sorted(r.actors.items())]
    return panel, keys, row
