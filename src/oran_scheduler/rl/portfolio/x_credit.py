"""X credit assignment from the physically observed outcome of each cell-TTI's own transmissions (training only).

Evidence (x_repair2/ROOT_CAUSE.md, experiments E6-E9 on the canonical initial actor):
  * The native X advantage is one scalar per world TTI, G_t - V(prefix), for every goal, bundle and residual decision of
    both cells. The X critic is exactly zero at start (zero heads, /1024 loss scale) and stays near zero in a bounded
    run, so the scalar is the uncentered world return: 72% of its variance is the TTI index (time to go).
  * Per-cohort native update directions push the greedy residual STOP margin toward STOP in 10 of 12 independent cohorts
    (mean cosine +0.32 with the margin gradient); centering by TTI reduces this to 7/12.
  * A TB transmitted at TTI t is first acknowledged in feedback record t + ack_delay - 1 (allocation/timely-byte
    correlation 0.35 at that lag, ~0 at the neighbouring lags); single residual decisions changed nothing in the other
    cell in matched common-random-number counterfactuals.
  * Per-UE credit rules whose STOP credit sums several users (STOP and picks not on one scale) give highly consistent
    but STOP-biased directions (11-12 of 12 toward STOP): consistency alone does not certify a correct direction.

Estimator `cell_immediate`. Every genuine decision of cell c at TTI t (all 16 components share it, as in the native
estimator, so every alternative at every decision is credited on one scale) receives

    A[t,c] = I[t,c] - b[t,c],   I[t,c] = D[t + lag, c],   lag = ack_delay - 1
    D[t,c] = s * (sum_u (1 + lam_u) timely_u[t] - sum_k lam_k failed_k[t]),   s = 8 / SCALE_BITS

D is exactly the action-dependent part of the cell's native Lagrangian step (the offered-demand terms are exogenous and
are dropped; D + exogenous = native step, checked). I is the cell's own ACK/deadline outcome at the barrier where the TB
of (t, c) is first acknowledged. The baseline b[t,c] is the mean of I at the same (TTI, cell) over the other cohorts of
the update block (block_loo) or over the previous W cohorts (window); training cohorts share the layout, so it removes
channel- and time-dependent expectations without depending on the credited cohort's actions. The batch is a drop-in
replacement for the native FrozenPrefixBatch: native PPO, the evidence gate and the trust guards are unchanged. Nothing
is predicted or fabricated, no future channel state is used and no actor input changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from oran_scheduler.simulator.phase4_objective import SCALE_BITS, TARGET_Q, CLASS_MISS
from .campaign_contract import validate_x_credit, X_CREDIT_ESTIMATORS as ESTIMATORS, X_CREDIT_BASELINES as BASELINES  # noqa: F401


def cell_action_rewards(trajectory, duals, *, active_cells):
    """[T,A] action-dependent Lagrangian step D of each active cell; verifies D + exogenous terms == native step."""
    ue = trajectory.physical_ue_feedback
    if ue is None:
        raise ValueError('X credit needs per-UE timely/failed feedback in every trajectory record')
    A = active_cells
    ue = ue[:, :A].double()                                        # [T,A,2,40]
    fb = trajectory.physical_feedback[:, :A].double()              # [T,A,44]
    lam = duals.detach().cpu().double()[:A]                        # [A,43]
    s = 8.0 / SCALE_BITS
    timely, failed = ue[:, :, 0], ue[:, :, 1]
    if not torch.allclose(s * timely.sum(-1), fb[:, :, 0], atol=1e-12, rtol=1e-9):
        raise ValueError('Per-UE timely bytes do not reconcile with the cell reward')
    cls = torch.arange(40) % 3
    failed_cls = torch.stack([failed[:, :, cls == k].sum(-1) for k in range(3)], -1)        # [T,A,3]
    D = s * ((1 + lam[None, :, :40]) * timely).sum(-1) - s * (lam[None, :, 40:] * failed_cls).sum(-1)
    # exogenous part from the per-UE costs: s(q offered_u - timely_u) => offered_u
    offered = (fb[:, :, 1:41] / s + timely) / TARGET_Q
    offered_cls = torch.stack([offered[:, :, cls == k].sum(-1) for k in range(3)], -1)
    E = s * (-(lam[None, :, :40] * TARGET_Q * offered).sum(-1)
             + (lam[None, :, 40:] * torch.tensor(CLASS_MISS, dtype=torch.float64) * offered_cls).sum(-1))
    native = fb[:, :, 0] - (fb[:, :, 1:] * lam[None]).sum(-1)
    if not torch.allclose(D + E, native, atol=1e-12, rtol=1e-9):
        raise ValueError('Action/exogenous decomposition does not reproduce the native Lagrangian step')
    return D


def immediate_credit(trajectory, duals, *, lag, active_cells):
    """[T,A] I[t,c] = D[t + lag, c] (0 beyond the cohort end)."""
    D = cell_action_rewards(trajectory, duals, active_cells=active_cells)
    out = torch.zeros_like(D)
    if lag < D.shape[0]:
        out[:D.shape[0] - lag] = D[lag:]
    return out


@dataclass
class CreditBatch:
    """Drop-in for FrozenPrefixBatch in prefix_ppo_epochs / pooled_prefix_ppo_epochs / surrogate_gradient."""
    trajectory: object
    frames: tuple
    advantages: dict
    advantage_scale: float
    credit: torch.Tensor
    baseline: torch.Tensor


def _batch(trajectory, credit, baseline, scale=None):
    adv = {}
    for rec in trajectory.records:
        t = rec.tti_index
        for c, snap in sorted(rec.actors.items()):
            a = float(credit[t, c] - baseline[t, c])
            for j, g in enumerate(snap.genuine.bool().tolist()):
                if g:
                    adv[(t, c, j)] = a
    if scale is None:
        scale = component_scale([adv])
    return CreditBatch(trajectory, (None,) * len(trajectory.records), adv, scale, credit, baseline)


def component_scale(advantage_dicts):
    vals = torch.tensor([v for d in advantage_dicts for v in d.values()], dtype=torch.float64)
    if vals.numel() < 2 or not bool(torch.isfinite(vals).all()):
        raise ValueError('Insufficient finite credit-assigned advantages')
    scale = float(vals.std(unbiased=False))
    if scale < 1e-12:
        raise ValueError('No physical-outcome contrast in this block; do not claim actor learning')
    return scale


def block_batches(trajectories, duals, *, lag, active_cells):
    """Leave-one-out baselines over the block's cohorts; one common advantage scale for the block."""
    I = torch.stack([immediate_credit(t, duals, lag=lag, active_cells=active_cells) for t in trajectories])
    K = I.shape[0]
    if K < 2:
        raise ValueError('Leave-one-out baselines need at least two cohorts')
    base = (I.sum(0, keepdim=True) - I) / (K - 1)
    raw = [_batch(t, I[k], base[k], scale=1.) for k, t in enumerate(trajectories)]
    scale = component_scale([b.advantages for b in raw])
    for b in raw:
        b.advantage_scale = scale
    return raw


class CreditWindow:
    """Baseline from the previous W cohorts' credit at the same (TTI, cell): per-cohort (native schedule) updates."""

    def __init__(self, window):
        self.window = window
        self.history = []

    def ready(self):
        return len(self.history) >= 1

    def batch(self, trajectory, duals, *, lag, active_cells):
        credit = immediate_credit(trajectory, duals, lag=lag, active_cells=active_cells)
        if not self.ready():
            raise ValueError('No baseline history yet')
        return _batch(trajectory, credit, torch.stack(self.history).mean(0))

    def push(self, trajectory, duals, *, lag, active_cells):
        self.history.append(immediate_credit(trajectory, duals, lag=lag, active_cells=active_cells))
        self.history = self.history[-self.window:]

    def state_dict(self):
        return dict(window=self.window, history=[h.clone() for h in self.history])

    def load_state_dict(self, state):
        if state['window'] != self.window:
            raise ValueError('Credit window size mismatch')
        self.history = [h.clone() for h in state['history']]
