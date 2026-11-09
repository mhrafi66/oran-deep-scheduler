"""Architecture R Slice 5D2A: causal full-network critic timeline.

The Slice 5D1 physical feedback is complete, but its actor snapshots are not
full-network pre-action states. This module requires all 21 arrived public
radio reports for *every* value-bearing physical TTI. No inference of
unreported UE/inter-cell information is allowed.

TTI 0 may be excluded from the value window only when it was a zero-reward,
zero-cost, no-actor warmup. No actor action occurs in passive/drain TTIs;
those prefix states are deterministic do-nothing placeholders, never PPO
samples. GAE uses the actual physical-time transitions and terminal drain.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Sequence

import torch

from oran_scheduler.rl.phase6_r_critic import RPrefixValueInput
from oran_scheduler.rl.phase6_r_network_critic import (
    NUM_CELLS, RPublishedCellLinks, RJointValueInput, RNetworkV64,
)
from oran_scheduler.rl.phase6_r_physical_trajectory import (
    RPhysicalTrajectory, RRecordedDecision,
)
from oran_scheduler.rl.phase6_r_prefix_ppo import (
    STAGES, STATES, COMPONENTS, COSTS, RTemporalTargets,
    RFrozenMultipliers, physical_time_gae, network_stage_advantages,
)
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors


_PUBLIC_TENSORS = (
    'ue', 'packet', 'packet_valid', 'history', 'history_valid', 'edge',
    'edge_valid', 'pair', 'rbg', 'global_features', 'prefix', 'ue_valid',
    'eligible',
)


def _frozen_public(p: Phase4CausalTensors) -> Phase4CausalTensors:
    return replace(p, **{name: getattr(p, name).detach().to('cpu', copy=True).contiguous()
                         for name in _PUBLIC_TENSORS})


def no_published_intercell_links(*, decision_tti: int) -> RPublishedCellLinks:
    """Explicitly all-invalid links: absence of measurements, NOT measured zeros.

    A future integration must replace this with actual arrived inter-cell
    reports. The label identifies the public absence-of-report condition.
    """
    if type(decision_tti) is not int or decision_tti < 1:
        raise ValueError('A prior public report is needed at the first decision')
    return RPublishedCellLinks(
        features=torch.zeros(NUM_CELLS, NUM_CELLS, 4),
        valid=torch.zeros(NUM_CELLS, NUM_CELLS, dtype=torch.bool),
        report_tti=decision_tti - 1,
        source_id='published:no-intercell-report-available',
    )


@dataclass(frozen=True)
class RPhysicalCriticFrame:
    """Public before-action snapshot for one 21-cell physical TTI."""
    tti_index: int
    full_cells: tuple[Phase4CausalTensors, ...]
    links: RPublishedCellLinks
    actors: Mapping[int, RRecordedDecision]

    @classmethod
    def capture(cls, *, tti_index: int,
                cells: Mapping[int, Phase4CausalTensors],
                links: RPublishedCellLinks,
                actors: Mapping[int, RRecordedDecision] | None = None) -> 'RPhysicalCriticFrame':
        if type(tti_index) is not int or tti_index < 1:
            raise ValueError('First public-radio value frame must follow warmup')
        if set(cells) != set(range(NUM_CELLS)):
            raise ValueError('All 21 full-pool public cell observations are required')
        if not isinstance(links, RPublishedCellLinks):
            raise TypeError('Inter-cell links must be explicitly published or all-invalid')
        links.validate(tti_index=tti_index, device=torch.device('cpu'))
        frozen = []
        for c in range(NUM_CELLS):
            p = cells[c]
            if not isinstance(p, Phase4CausalTensors) or p.tti_index != tti_index:
                raise ValueError(f'Cell {c} missing a public snapshot for TTI {tti_index}')
            p.require_radio()
            if p.report_tti is None or not 0 <= p.report_tti < tti_index:
                raise ValueError('Radio must be published strictly before decision TTI')
            q = _frozen_public(p)
            # Validate complete feature schema before accepting a frozen frame.
            RPrefixValueInput(q, torch.zeros(18,40,dtype=torch.bool),
                              torch.zeros(18,dtype=torch.bool), 0).validate()
            frozen.append(q)
        act = {} if actors is None else dict(actors)
        for c, decision in act.items():
            if c not in range(NUM_CELLS) or not isinstance(decision, RRecordedDecision):
                raise ValueError('Invalid recorded actor in critic frame')
            q = frozen[c]
            if (decision.observation.tti_index != tti_index or
                decision.full_public.report_tti != q.report_tti or
                decision.full_public.radio_source_id != q.radio_source_id or
                any(not torch.equal(getattr(decision.full_public, n), getattr(q, n))
                    for n in _PUBLIC_TENSORS)):
                raise ValueError('Actor action and critic snapshot differ in public information')
        frozen_links = RPublishedCellLinks(
            links.features.detach().to('cpu',copy=True),
            links.valid.detach().to('cpu',copy=True),
            links.report_tti, links.source_id,
        )
        return cls(tti_index, tuple(frozen), frozen_links, MappingProxyType(act))

    def joint(self, stage: int) -> RJointValueInput:
        """Build prefix *before* stage's next action, never the future choice."""
        if type(stage) is not int or not 0 <= stage <= STAGES:
            raise ValueError('Stage must be 0..8')
        out = []
        for c, p in enumerate(self.full_cells):
            incidence = torch.zeros(18,40,dtype=torch.bool)
            stopped = torch.zeros(18,dtype=torch.bool)
            if c in self.actors:
                decision = self.actors[c]
                candidate_ids = decision.observation.candidate_ids
                for j in range(stage):
                    for band, slot in enumerate(decision.actions[j].tolist()):
                        if slot == 0:
                            stopped[band] = True
                            continue
                        if stopped[band] or slot < 1 or slot > len(candidate_ids):
                            raise ValueError('Nonabsorbing STOP or invalid actor slot')
                        uid = candidate_ids[slot - 1]
                        if uid < 0 or incidence[band,uid]:
                            raise ValueError('Padded or duplicate prefix user')
                        incidence[band,uid] = True
            prefix = RPrefixValueInput(p, incidence, stopped, stage)
            prefix.validate()
            out.append(prefix)
        joint = RJointValueInput(tuple(out), self.links)
        joint.validate()
        return joint


@dataclass(frozen=True)
class RPhysicalCriticTargets:
    physical_ttis: tuple[int, ...]
    frozen_values: torch.Tensor       # [T,9,21,44], actual frozen critic predictions
    value_valid: torch.Tensor         # [T,9,21,44] padded-UE masking
    old_logp: torch.Tensor           # [T,8,21] -- only actors present
    genuine: torch.Tensor            # [T,8,21] -- absent/deterministic excluded
    temporal: RTemporalTargets
    scalar_advantages: torch.Tensor  # [T,8], nontrainable


def evaluate_physical_critic(*, trajectory: RPhysicalTrajectory,
                             frames: Sequence[RPhysicalCriticFrame],
                             critic: RNetworkV64,
                             frozen_multipliers: RFrozenMultipliers,
                             physical_lambda: float = .95,
                             normalize_advantages: bool = True) -> RPhysicalCriticTargets:
    """Frozen critic + real event-time GAE; never updates actor or critic.

    TTI 0 precedes the first actor decision. Require zero reward and
    no actor at TTI 0. Its packet-offer costs remain in the recorded
    trajectory and final ledger, but are not assigned to later actions.
    All subsequent drain/ACK TTIs remain in the GAE.
    """
    if not isinstance(trajectory, RPhysicalTrajectory) or not trajectory.terminal:
        raise ValueError('Require terminal physical trajectory with full drain')
    if not isinstance(critic, RNetworkV64):
        raise TypeError('Expected Architecture R centralized critic')
    if not isinstance(frozen_multipliers, RFrozenMultipliers):
        raise TypeError('Expected frozen 21-cell cost multipliers')
    if (len(trajectory.records) < 2 or trajectory.at(0).actors or
        bool(trajectory.at(0).feedback[:, 0].any())):
        raise ValueError('Cannot omit an actor-controlled or rewarded TTI 0')
    timeline = tuple(range(1, len(trajectory.records)))
    if len(frames) != len(timeline) or any(f.tti_index != t for f,t in zip(frames,timeline)):
        raise ValueError('Critic snapshots must cover every physical TTI after warmup')
    for t, f in zip(timeline, frames):
        if set(f.actors) != set(trajectory.at(t).actors):
            raise ValueError('Critic-frame actor presence differs from physical evidence')
    device = next(critic.parameters()).device
    param_dtype = next(critic.parameters()).dtype
    if param_dtype != torch.float32:
        raise ValueError('Expected float32 Architecture R value network')
    values, masks = [], []
    logps, genuines = [], []
    with torch.no_grad():
        for f in frames:
            v, valid = [], []
            for stage in range(STATES):
                joint = f.joint(stage).to(device)
                v.append(critic(joint).detach().to('cpu'))
                valid.append(RNetworkV64.value_mask(joint).detach().to('cpu'))
            values.append(torch.stack(v))
            masks.append(torch.stack(valid))
            logp = torch.zeros(STAGES, NUM_CELLS)
            genuine = torch.zeros(STAGES, NUM_CELLS,dtype=torch.bool)
            for c, a in f.actors.items():
                logp[:,c] = a.old_stage_logp
                genuine[:,c] = a.genuine
            logps.append(logp)
            genuines.append(genuine)
    old_logp = torch.stack(logps)
    genuine = torch.stack(genuines)
    frozen_values = torch.stack(values)
    value_valid = torch.stack(masks)
    feedback = trajectory.physical_feedback[1:].to(frozen_values.dtype)
    frozen_multipliers = RFrozenMultipliers.snapshot(
        frozen_multipliers.weights.to(frozen_values.dtype))
    targets = physical_time_gae(
        frozen_prefix_values=frozen_values, physical_feedback=feedback,
        bootstrap=None, terminal=True, physical_lambda=physical_lambda,
    )
    scalar = network_stage_advantages(targets, frozen_multipliers,
                                      normalize=normalize_advantages)
    if (frozen_values.shape != (len(timeline),STATES,NUM_CELLS,COMPONENTS) or
        scalar.shape != (len(timeline),STAGES) or
        old_logp.shape != (len(timeline),STAGES,NUM_CELLS) or
        bool((~torch.isfinite(scalar)).any()) or
        bool((~torch.isfinite(frozen_values)).any())):
        raise AssertionError('Physical-time critic batch has incorrect shape or nonfinite values')
    return RPhysicalCriticTargets(timeline, frozen_values, value_valid,
                                  old_logp, genuine, targets, scalar)
