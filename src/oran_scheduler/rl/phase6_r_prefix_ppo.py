"""Architecture R / Slice 4: physical-time vector GAE and prefix-state PPO.

Numerical learner *interface*, not the live Sionna rollout collector. World
transitions are jointly synchronous; each cell's action law stays local. Eight
parallel construction stages per physical TTI have zero physical time, then
one PHY transition carries the actual ORIGINAL-PACKET reward and 43 costs.

Old log probabilities/values and multipliers MUST remain frozen for an update.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from oran_scheduler.rl.phase6_r_actor import (
    RObservation, RRelationalActor, RTrace, STAGES, M,
)
from oran_scheduler.rl.phase6_r_critic import RPrefixValueInput, COMPONENTS, USERS
from oran_scheduler.rl.phase6_r_network_critic import (
    NUM_CELLS, RJointValueInput, RPublishedCellLinks,
)
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors

STATES = STAGES + 1                  # 8 construction states + PHY-boundary state
COSTS = COMPONENTS - 1


def _tensor(t: torch.Tensor, shape: tuple[int, ...], name: str,
            *, boolean: bool = False) -> None:
    if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape:
        raise ValueError(f'{name} must have shape {shape}')
    if boolean:
        if t.dtype != torch.bool:
            raise TypeError(f'{name} must have boolean dtype')
    elif not t.is_floating_point() or not bool(torch.isfinite(t).all()):
        raise ValueError(f'{name} must be finite floating tensor')


@dataclass(frozen=True)
class RTemporalTargets:
    advantages: torch.Tensor            # [T,9,21,44] frozen, including boundary states
    returns: torch.Tensor               # [T,9,21,44] frozen
    physical_feedback: torch.Tensor      # [T,21,44] publicly confirmed ONLY
    terminal: bool


def physical_time_gae(*, frozen_prefix_values: torch.Tensor,
                      physical_feedback: torch.Tensor,
                      bootstrap: torch.Tensor | None,
                      terminal: bool,
                      physical_lambda: float = .95) -> RTemporalTargets:
    """Compute C7 exactly over T x (8 internal + 1 physical) transitions.

    All inputs are frozen critic predictions (not trainable graph links).
    `prefix_values[t,8]` is the value *after* the eighth internal action,
    but before PHY. `prefix_values[t+1,0]` is the post-PHY next state.
    For truncated rollouts `bootstrap` is mandatory. At a genuine terminal,
    bootstrap is ignored/zero, never used as an artificial value target.
    """
    if not isinstance(physical_feedback, torch.Tensor) or physical_feedback.ndim != 3:
        raise ValueError('physical_feedback must be [T,21,44]')
    t = physical_feedback.shape[0]
    if t < 1:
        raise ValueError('A rollout must contain at least one complete world TTI')
    _tensor(physical_feedback, (t, NUM_CELLS, COMPONENTS), 'physical_feedback')
    _tensor(frozen_prefix_values, (t, STATES, NUM_CELLS, COMPONENTS), 'frozen_prefix_values')
    if frozen_prefix_values.device != physical_feedback.device or frozen_prefix_values.dtype != physical_feedback.dtype:
        raise ValueError('Feedback and critic predictions must share device/dtype')
    if type(terminal) is not bool:
        raise TypeError('terminal must be a bool, not a truncation proxy')
    if not isinstance(physical_lambda, (int, float)) or not 0. <= physical_lambda <= 1.:
        raise ValueError('physical_lambda must be between zero and one')
    if bootstrap is None:
        if not terminal:
            raise ValueError('Truncated rollout requires an actual frozen critic bootstrap')
        bootstrap = torch.zeros(NUM_CELLS, COMPONENTS, dtype=frozen_prefix_values.dtype,
                                device=frozen_prefix_values.device)
    _tensor(bootstrap, (NUM_CELLS, COMPONENTS), 'bootstrap')
    if bootstrap.device != physical_feedback.device or bootstrap.dtype != physical_feedback.dtype:
        raise ValueError('Bootstrap must share feedback device/dtype')

    with torch.no_grad():
        # The last state is the actual next prefix value, not the last PHY value.
        current = frozen_prefix_values.detach().reshape(t * STATES, NUM_CELLS, COMPONENTS)
        last = torch.zeros_like(bootstrap) if terminal else bootstrap.detach()
        next_values = torch.cat((current[1:], last.unsqueeze(0)), dim=0)
        events = torch.zeros_like(current)
        events[STAGES::STATES] = physical_feedback.detach()
        advantage = torch.zeros_like(current)
        accum = torch.zeros_like(last)
        for k in range(t * STATES - 1, -1, -1):
            boundary = k % STATES == STAGES
            discount = 0. if (terminal and k == t * STATES - 1) else 1.
            trace_lambda = physical_lambda if boundary else 1.
            delta = events[k] + discount * next_values[k] - current[k]
            accum = delta + discount * trace_lambda * accum
            advantage[k] = accum
        advantage = advantage.reshape(t, STATES, NUM_CELLS, COMPONENTS)
        targets = advantage + frozen_prefix_values.detach()
        return RTemporalTargets(advantage, targets, physical_feedback.detach().clone(), terminal)


@dataclass(frozen=True)
class RFrozenMultipliers:
    """A snapshot of 21 x 43 nonnegative dual prices, frozen during PPO epochs."""
    weights: torch.Tensor

    @classmethod
    def snapshot(cls, weights: torch.Tensor) -> 'RFrozenMultipliers':
        _tensor(weights, (NUM_CELLS, COSTS), 'multipliers')
        if bool((weights < 0).any()):
            raise ValueError('Lagrange multipliers must be nonnegative')
        return cls(weights.detach().clone())


def network_stage_advantages(targets: RTemporalTargets,
                             multipliers: RFrozenMultipliers,
                             *, normalize: bool = True) -> torch.Tensor:
    """A_lambda[t,j] = mean_c(A_reward[c] - sum_v lambda[c,v] A_cost[c,v]).

    Divide by ONE whole-batch standard deviation after scalarization; do not
    separately normalize reward and each of 903 cost components. No centering.
    """
    a = targets.advantages
    if a.ndim != 4 or a.shape[1:] != (STATES, NUM_CELLS, COMPONENTS):
        raise ValueError('Unexpected physical-time target shape')
    _tensor(multipliers.weights, (NUM_CELLS, COSTS), 'multipliers')
    if a.device != multipliers.weights.device or a.dtype != multipliers.weights.dtype:
        raise ValueError('Multipliers must share advantage device and dtype')
    with torch.no_grad():
        stages = a[:, :STAGES]
        per_cell = stages[..., 0] - (stages[..., 1:] * multipliers.weights).sum(dim=-1)
        scalar = per_cell.mean(dim=-1)
        if normalize:
            scale = scalar.std(unbiased=False)
            # Constant/small batches retain original units rather than explode.
            if bool(scale > 1e-6):
                scalar = scalar / scale
        return scalar.detach()


@dataclass(frozen=True)
class RActorWorldSample:
    """A synchronized TTI of 21 local actor decisions; no physical execution."""
    actions: torch.Tensor           # [21,8,18] int, 0=STOP
    old_stage_logp: torch.Tensor    # [8,21] detached
    genuine: torch.Tensor           # [8,21] where some RBG has >1 legal action
    legal_masks: torch.Tensor       # [21,8,18,11] saved for exact replay audit
    tti_index: int


def sample_local_world(actor: RRelationalActor,
                       observations: Sequence[RObservation],
                       *, greedy: bool = False,
                       generator: torch.Generator | None = None) -> RActorWorldSample:
    if len(observations) != NUM_CELLS:
        raise ValueError('Exactly 21 independently observed local cells required')
    tti = observations[0].tti_index
    device = observations[0].ue.device
    traces: list[RTrace] = []
    with torch.no_grad():
        for obs in observations:
            obs.validate()
            if obs.tti_index != tti or obs.ue.device != device:
                raise ValueError('All local observations must share TTI and device')
            traces.append(actor.rollout(obs, greedy=greedy, generator=generator))
    masks = torch.stack([x.legal_masks for x in traces])
    genuine = torch.stack([x.legal_masks[:, :, 1:].any(dim=(1,2)) for x in traces], dim=1)
    return RActorWorldSample(
        torch.stack([x.actions for x in traces]),
        torch.stack([x.stage_logp.detach() for x in traces], dim=1),
        genuine, masks, tti,
    )


@dataclass(frozen=True)
class RActorReplay:
    stage_logp: torch.Tensor       # [8,21] differentiable, entire 18-RBG product
    entropy: torch.Tensor          # [8,21] sum of branch conditional entropies
    genuine: torch.Tensor          # [8,21]


def replay_local_world(actor: RRelationalActor,
                       observations: Sequence[RObservation],
                       original: RActorWorldSample) -> RActorReplay:
    if len(observations) != NUM_CELLS:
        raise ValueError('Expected 21 local actor observations')
    if original.actions.shape != (NUM_CELLS, STAGES, M) or original.actions.dtype not in (torch.int32,torch.int64):
        raise ValueError('Wrong frozen action-trace format')
    if original.old_stage_logp.shape != (STAGES, NUM_CELLS) or original.genuine.shape != (STAGES, NUM_CELLS):
        raise ValueError('Wrong old trace metadata shape')
    if original.legal_masks.shape != (NUM_CELLS, STAGES, M, 11):
        raise ValueError('Wrong saved legality mask shape')
    traces = []
    for c, obs in enumerate(observations):
        if obs.tti_index != original.tti_index:
            raise ValueError('Rollout was recorded at a different physical TTI')
        tr = actor.rollout(obs, actions=original.actions[c])
        if not torch.equal(tr.legal_masks, original.legal_masks[c]):
            raise ValueError('Replayed legality masks differ from original causal state')
        traces.append(tr)
    stage_logp = torch.stack([x.stage_logp for x in traces], dim=1)
    entropy = torch.stack([x.stage_entropy for x in traces], dim=1)
    genuine = torch.stack([x.legal_masks[:, :, 1:].any(dim=(1,2)) for x in traces], dim=1)
    if not torch.equal(genuine, original.genuine):
        raise ValueError('Genuine-action mask changed under replay')
    return RActorReplay(stage_logp, entropy, genuine)


def build_joint_prefix(*, full_cells: Sequence[Phase4CausalTensors],
                       observations: Sequence[RObservation],
                       sample: RActorWorldSample, stage: int,
                       links: RPublishedCellLinks) -> RJointValueInput:
    """Rebuild the *previous* committed prefix in full 40-UE identities.

    Stage 0 is empty; stage j includes only actions from [0,j), never stage j.
    The same-stage 21-cell prefix matches the synchronous round-4 barrier.
    """
    if type(stage) is not int or not 0 <= stage <= STAGES:
        raise ValueError('Stage must be 0..8')
    if len(full_cells) != NUM_CELLS or len(observations) != NUM_CELLS:
        raise ValueError('Exactly 21 full-pool cells required')
    if sample.actions.shape != (NUM_CELLS, STAGES, M):
        raise ValueError('Invalid action trace format')
    local = []
    for c, (full, obs) in enumerate(zip(full_cells, observations)):
        if full.tti_index != sample.tti_index or obs.tti_index != full.tti_index:
            raise ValueError('Full-pool observation and actor trace TTI mismatch')
        incidence = torch.zeros(M, USERS, device=full.ue.device, dtype=torch.bool)
        stopped = torch.zeros(M, device=full.ue.device, dtype=torch.bool)
        for j in range(stage):
            for m, a in enumerate(sample.actions[c, j].tolist()):
                if a == 0:
                    stopped[m] = True
                    continue
                if not 1 <= a <= len(obs.candidate_ids) or bool(stopped[m]):
                    raise ValueError('Illegal action or nonabsorbing STOP in full-pool prefix')
                ue_id = obs.candidate_ids[a - 1]
                if not 0 <= ue_id < USERS or bool(incidence[m, ue_id]):
                    raise ValueError('Unadmitted/padded or duplicate selected UE')
                incidence[m, ue_id] = True
        prefix = RPrefixValueInput(full, incidence, stopped, stage)
        prefix.validate()
        local.append(prefix)
    out = RJointValueInput(tuple(local), links)
    out.validate()
    return out


@dataclass(frozen=True)
class RPPOMetrics:
    policy_loss: torch.Tensor
    entropy_bonus: torch.Tensor
    approx_kl_per_cell: torch.Tensor
    clipped_fraction: torch.Tensor
    early_stop: bool


def prefix_ppo_loss(*, current_logp: torch.Tensor, old_logp: torch.Tensor,
                    entropy: torch.Tensor, genuine: torch.Tensor,
                    scalar_advantage: torch.Tensor,
                    clip_epsilon: float = .1,
                    entropy_coefficient: float = .001,
                    kl_limit_per_cell: float = .02) -> RPPOMetrics:
    """R2: PPO clip on each WHOLE (18-RBG) cell-stage likelihood ratio.

    Normalizer is *number of physical world TTIs* T, never active stages or
    active cells. No branch-specific clipping; deterministic padding excluded.
    The KL budget is evaluated per cell per complete trace (sum over stages).
    """
    if not isinstance(current_logp, torch.Tensor) or current_logp.ndim != 3:
        raise ValueError('current_logp must have shape [T,8,21]')
    t = current_logp.shape[0]
    if t < 1:
        raise ValueError('At least one physical world TTI required')
    shape = (t, STAGES, NUM_CELLS)
    for tensor, name in ((current_logp, 'current_logp'), (old_logp,'old_logp'), (entropy,'entropy')):
        _tensor(tensor, shape, name)
        if tensor.device != current_logp.device or tensor.dtype != current_logp.dtype:
            raise ValueError('PPO tensors require same device and dtype')
    _tensor(genuine, shape, 'genuine', boolean=True)
    _tensor(scalar_advantage, (t, STAGES), 'scalar_advantage')
    if genuine.device != current_logp.device or scalar_advantage.device != current_logp.device or scalar_advantage.dtype != current_logp.dtype:
        raise ValueError('Masks and advantages must be on same device/dtype')
    if bool((entropy < 0).any()):
        raise ValueError('Conditional entropies must be nonnegative')
    if not 0 < clip_epsilon < 1 or entropy_coefficient < 0 or kl_limit_per_cell <= 0:
        raise ValueError('Invalid PPO hyperparameters')
    mask = genuine.to(current_logp.dtype)
    logratio = current_logp - old_logp.detach()
    # Avoid exp overflow while retaining the usual clipped surrogate for all
    # realistic PPO updates. Abort before accepting extreme policy divergence.
    if bool((logratio[genuine].abs() > 30.).any()):
        raise ValueError('PPO policy drift exceeds safe log-ratio bound')
    ratio = torch.exp(logratio.clamp(-30.,30.))
    a = scalar_advantage.detach()[:, :, None]
    surrogate = torch.minimum(ratio * a, ratio.clamp(1-clip_epsilon,1+clip_epsilon) * a)
    policy = -(surrogate * mask).sum() / t
    entropy_bonus = (entropy * mask).sum() * entropy_coefficient / t
    # Positive sample estimate of KL, measured per cell per complete TTI trace.
    approx = (((ratio - 1.) - logratio) * mask).sum() / (t * NUM_CELLS)
    clipped = (((ratio-1.).abs() > clip_epsilon).to(mask.dtype) * mask).sum() / mask.sum().clamp_min(1.)
    return RPPOMetrics(policy, entropy_bonus, approx.detach(), clipped.detach(),
                       bool(approx.detach() > kl_limit_per_cell))


def component_value_loss(*, current_values: torch.Tensor,
                         frozen_targets: torch.Tensor,
                         valid: torch.Tensor) -> torch.Tensor:
    """Masked 44-component MSE, with the fixed 44-head denominator per cell.

    Padded UE heads are zero-weighted, *not* removed from the denominator.
    Targets are frozen; optimizer may only change current critic predictions.
    """
    if not isinstance(current_values, torch.Tensor) or current_values.ndim != 4:
        raise ValueError('current_values must be [T,9,21,44]')
    t = current_values.shape[0]
    shape = (t, STATES, NUM_CELLS, COMPONENTS)
    for x, label in ((current_values,'current_values'), (frozen_targets,'frozen_targets')):
        _tensor(x, shape, label)
    _tensor(valid, shape, 'valid', boolean=True)
    if current_values.device != frozen_targets.device or current_values.device != valid.device:
        raise ValueError('Critic tensors/masks must share device')
    if current_values.dtype != frozen_targets.dtype:
        raise ValueError('Critic tensors must share dtype')
    err = (current_values - frozen_targets.detach()).square() * valid.to(current_values.dtype)
    return err.sum() / (t * STATES * NUM_CELLS * COMPONENTS)
