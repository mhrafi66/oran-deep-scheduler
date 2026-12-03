"""Decision-level credit analysis for X (scratch).

decisions(snap)   -> list of genuine decisions of one cell-TTI snapshot with their kind and UE/band identity
replay_logps(...) -> differentiable per-decision log-probabilities under an actor (per-band for residual stages)
estimators(...)   -> per-decision advantages under several credit-assignment rules
"""
import torch
from oran_scheduler.rl.portfolio import x_actor as XA
from oran_scheduler.simulator.phase4_objective import SCALE_BITS, TARGET_Q, CLASS_MISS

from oran_scheduler.rl.portfolio import x_bundles as XB
_CAP = None
_GOALS = None


def _capture(logits, legal, action=None, **kw):
    a, lp, ent = _ORIG(logits, legal, action, **kw)
    if _CAP is not None and logits.dim() == 2 and logits.shape[0] == 18:
        _CAP.append((lp, ent, legal, logits))
    return a, lp, ent


def _capture_goal(logits, legal, action=None, **kw):
    a, lp, ent = _ORIG(logits, legal, action, **kw)
    if _GOALS is not None and logits.dim() == 1 and logits.shape[0] == 41:
        _GOALS.append((logits.detach(), legal))
    return a, lp, ent


_ORIG = XA.masked_choice
XA.masked_choice = _capture
XB.masked_choice = _capture_goal


def replay(actor, snap, margins=False):
    """Teacher-forced replay; returns (live trace, band_lp [8,18], band_ent [8,18], band_legal [8,18,11]) and, with
    margins=True, also (goal_logits list, band_logits [8,18,11]) for greedy-margin diagnostics."""
    global _CAP, _GOALS
    _CAP = []; _GOALS = []
    try:
        live = snap.replay(actor)
        caps = _CAP; goals = _GOALS
    finally:
        _CAP = None; _GOALS = None
    if len(caps) != 8:
        raise RuntimeError(f'expected 8 residual stages, captured {len(caps)}')
    lp = torch.stack([c[0] for c in caps]); ent = torch.stack([c[1] for c in caps]); legal = torch.stack([c[2] for c in caps])
    if not torch.allclose(lp.sum(-1), live.component_logps[8:], atol=1e-5):
        raise RuntimeError('band log-probabilities do not sum to the residual component')
    if margins:
        return live, lp, ent, legal, goals, torch.stack([c[3].detach() for c in caps])
    return live, lp, ent, legal


def greedy_margins(goals, band_logits, band_legal):
    """Round-0 goal margin (STOP logit - best legal goal logit) and stage-0 residual margins on genuine bands."""
    out = {}
    if goals:
        lg, legal = goals[0]
        if bool(legal[1:].any()):
            out['goal'] = float(lg[0] - lg[1:][legal[1:]].max())
    lg, legal = band_logits[0], band_legal[0]
    gen = legal[:, 1:].any(-1)
    if bool(gen.any()):
        best = lg[:, 1:].masked_fill(~legal[:, 1:], float('-inf')).max(-1).values
        out['band'] = [float(x) for x in (lg[:, 0] - best)[gen]]
    return out


def decisions(snap, legal):
    """Genuine decisions: ('goal', j, ue|-1), ('bundle', j, ue), ('band', s, b, ue|-1). legal: [8,18,11]."""
    tr = snap.native_trace
    ids = list(snap.observation.candidate_ids)
    gen = snap.genuine.bool().tolist()
    out = []
    for j in range(4):
        g = int(tr.goal_actions[j])
        ue = ids[(g - 1) // 4] if g > 0 else -1
        if gen[2 * j]:
            out.append(('goal', j, ue))
        if gen[2 * j + 1]:
            out.append(('bundle', j, ue))
    acts = tr.actions  # [8,18] residual, 0 STOP, k -> candidate k-1
    for s in range(8):
        for b in range(18):
            lg = legal[s, b]
            if bool(lg[1:].any()):
                a = int(acts[s, b])
                out.append(('band', s, b, ids[a - 1] if a > 0 else -1))
    return out


def lagrangian_parts(extras, prices, A):
    """Per-cell action-dependent (D) and exogenous (E) Lagrangian step terms, and per-UE action terms.
    prices [21,43]. Returns D[T,A], E[T,A], Du[T,A,40] (timely terms only)."""
    timely = extras['timely'].double(); offered = extras['offered'].double(); failed = extras['failed'].double()
    lam = prices.double()[:A]
    s = 8.0 / SCALE_BITS
    Du = s * timely * (1 + lam[None, :, :40])
    fail = s * (failed * lam[None, :, 40:]).sum(-1)
    D = Du.sum(-1) - fail
    m = torch.tensor(CLASS_MISS, dtype=torch.float64)
    off_cls = torch.stack([offered[:, :, k::3].sum(-1) for k in range(3)], -1)
    E = s * (-(offered * lam[None, :, :40] * TARGET_Q).sum(-1) + (off_cls * m * lam[None, :, 40:]).sum(-1))
    return D, E, Du


def to_go(x):
    """Undiscounted reward-to-go along dim 0."""
    return torch.flip(torch.cumsum(torch.flip(x, (0,)), 0), (0,))
