"""Phase IV variable-boundary, vector-valued GAE (Round 3).

Internal construction decisions are zero-time transitions with reward/cost 0,
gamma=1, lambda=1. One final physical transition per TTI has gamma=1,
lambda=.95 (default), and the observed original-packet event vector. True
terminal has gamma=0. A rollout truncation is NOT terminal and bootstraps.

This is a numerical target helper, not a replacement Nokia PPO trainer.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Phase4TraceRow:
    physical_boundary: bool
    terminated: bool = False
    reward_and_costs: tuple[float, ...] | None = None


def compute_phase4_gae(
    *, rows: tuple[Phase4TraceRow, ...],
    values: torch.Tensor,
    physical_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return advantages and value targets, [trace length, components].

    `values` contains a frozen critic prediction for every current state and
    the actual NEXT state, so its length is len(rows)+1. At real terminal,
    values[-1] is ignored. At truncated rollouts, keep the bootstrap.
    """
    if not rows:
        raise ValueError('At least one decision is required')
    if not isinstance(values, torch.Tensor) or not values.is_floating_point() or values.ndim != 2:
        raise ValueError('values must be [N+1, components] floating tensor')
    if values.shape[0] != len(rows) + 1 or values.shape[1] < 2:
        raise ValueError('Missing one next-state value or component')
    if not bool(torch.isfinite(values).all()):
        raise ValueError('Nonfinite critic values')
    if not isinstance(physical_lambda, (int, float)) or not 0 <= physical_lambda <= 1:
        raise ValueError('physical_lambda must be between zero and one')
    if not any(row.physical_boundary for row in rows):
        raise ValueError('There must be at least one actual physical boundary')
    if not rows[-1].physical_boundary:
        raise ValueError('Trace must end at a whole physical-TTI boundary')
    for i, row in enumerate(rows):
        if not isinstance(row, Phase4TraceRow):
            raise TypeError('Trace must contain Phase4TraceRow')
        if row.terminated and (not row.physical_boundary or i != len(rows) - 1):
            raise ValueError('True terminal is only valid at the last physical boundary')
        if not row.physical_boundary and row.reward_and_costs is not None:
            if any(v != 0. for v in row.reward_and_costs):
                raise ValueError('An internal zero-time decision cannot carry reward/cost')
        if row.physical_boundary and row.reward_and_costs is None:
            raise ValueError('Physical boundary must carry actual reward and 43 costs')
        if row.reward_and_costs is not None:
            if len(row.reward_and_costs) != values.shape[1]:
                raise ValueError('Trace component count differs from critic output')
            if not bool(torch.isfinite(torch.tensor(row.reward_and_costs)).all()):
                raise ValueError('Nonfinite reward or cost')
    rewards = torch.zeros_like(values[:-1])
    gamma = torch.ones(len(rows), dtype=values.dtype, device=values.device)
    trace = torch.ones(len(rows), dtype=values.dtype, device=values.device)
    for i, row in enumerate(rows):
        if row.physical_boundary:
            rewards[i] = torch.as_tensor(row.reward_and_costs, dtype=values.dtype, device=values.device)
            trace[i] = physical_lambda
        if row.terminated:
            gamma[i] = 0.
    advantage = torch.zeros_like(rewards)
    accumulator = torch.zeros_like(rewards[0])
    for i in range(len(rows) - 1, -1, -1):
        delta = rewards[i] + gamma[i] * values[i + 1] - values[i]
        accumulator = delta + gamma[i] * trace[i] * accumulator
        advantage[i] = accumulator
    return advantage, advantage + values[:-1]


def make_tti_trace(*, prefix_count: int, reward: float,
                   costs: tuple[float, ...], terminated: bool = False) -> tuple[Phase4TraceRow, ...]:
    """Return exactly `prefix_count` zero-time decisions + one PHY boundary."""
    if type(prefix_count) is not int or prefix_count < 0:
        raise ValueError('prefix_count must be nonnegative')
    if len(costs) != 43:
        raise ValueError('Phase IV requires 43 costs (40 UE + three classes)')
    return (tuple(Phase4TraceRow(False) for _ in range(prefix_count))
            + (Phase4TraceRow(True, terminated, (reward, *costs)),))
