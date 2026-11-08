"""Architecture R / Slice 5D1: immutable evidence from real physical TTIs.

This module records *observed* synchronized world feedback, frozen local
policy traces, and causal full-pool observations. No value prediction, GAE,
policy update, synthetic ACK, or channel model lives here.

The recorded 44-dimensional feedback per cell is exactly:
    (publicly confirmed original-packet reward, 40 UE costs, 3 class costs).
Every physical TTI is recorded, including warmup and ACK/drain TTIs. An absent
actor is explicitly absent, never an inferred action with log-probability zero.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Mapping

import torch

from oran_scheduler.rl.phase6_r_actor import RObservation, RTrace, STAGES, M, ACTIONS
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors

NUM_CELLS = 21
COMPONENTS = 44


def _copy_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to('cpu', copy=True).contiguous()
    return value


def _snapshot_dataclass(value):
    return replace(value, **{
        f.name: _copy_cpu(getattr(value, f.name))
        for f in fields(value) if isinstance(getattr(value, f.name), torch.Tensor)
    })


@dataclass(frozen=True)
class RRecordedDecision:
    """An actual pre-PHY local actor decision and its replayable public inputs."""
    observation: RObservation
    full_public: Phase4CausalTensors
    actions: torch.Tensor           # [8,18] categorical 0=STOP, 1..10
    legal_masks: torch.Tensor       # [8,18,11], exact sampled legality
    old_stage_logp: torch.Tensor    # [8], policy frozen at sampling time
    genuine: torch.Tensor           # [8], at least one true stochastic branch
    forced_retry_ues: tuple[int, ...]

    @classmethod
    def capture(cls, *, observation: RObservation, full_public: Phase4CausalTensors,
                trace: RTrace, forced_retry_ues: tuple[int, ...] = ()) -> 'RRecordedDecision':
        """Capture before running the synchronized PHY barrier."""
        observation.validate()
        full_public.require_radio()
        if (observation.tti_index != full_public.tti_index or
                observation.report_tti != full_public.report_tti or
                observation.radio_source_id != full_public.radio_source_id):
            raise ValueError('Actor and full-pool inputs must use the same public report')
        if not isinstance(trace, RTrace):
            raise TypeError('Expected a real Architecture R action trace')
        if trace.actions.shape != (STAGES, M) or trace.actions.dtype not in (torch.int32, torch.int64):
            raise ValueError('Invalid actor actions')
        if trace.legal_masks.shape != (STAGES, M, ACTIONS) or trace.legal_masks.dtype != torch.bool:
            raise ValueError('Invalid actor legal masks')
        if trace.stage_logp.shape != (STAGES,) or not bool(torch.isfinite(trace.stage_logp).all()):
            raise ValueError('Invalid actor stage log probabilities')
        if not bool(torch.allclose(trace.logp.detach(), trace.stage_logp.detach().sum(), atol=1e-4)):
            raise ValueError('Trace log probability disagrees with its stages')
        if not bool(trace.legal_masks.gather(-1, trace.actions.long().unsqueeze(-1)).all()):
            raise ValueError('A sampled action violates its saved legality mask')
        retries = tuple(int(x) for x in forced_retry_ues)
        if len(set(retries)) != len(retries) or any(x not in observation.candidate_ids for x in retries):
            raise ValueError('Forced retries must belong to the local shortlist')
        snapshot = cls(
            observation=_snapshot_dataclass(observation),
            full_public=_snapshot_dataclass(full_public),
            actions=_copy_cpu(trace.actions),
            legal_masks=_copy_cpu(trace.legal_masks),
            old_stage_logp=_copy_cpu(trace.stage_logp),
            genuine=_copy_cpu(trace.legal_masks[:, :, 1:].any(dim=(1, 2))),
            forced_retry_ues=retries,
        )
        snapshot.observation.validate()
        return snapshot


@dataclass(frozen=True)
class RPhysicalTTIRecord:
    tti_index: int
    feedback: torch.Tensor            # [21,44] reward + 43 observed costs
    actors: Mapping[int, RRecordedDecision]
    terminated: bool


@dataclass(frozen=True)
class RPhysicalTrajectory:
    """Chronological physical evidence, *not* a finished PPO optimization batch."""
    records: tuple[RPhysicalTTIRecord, ...]

    @property
    def physical_feedback(self) -> torch.Tensor:
        return torch.stack([r.feedback for r in self.records])

    @property
    def actor_ttis(self) -> tuple[int, ...]:
        return tuple(r.tti_index for r in self.records if r.actors)

    @property
    def actor_presence(self) -> torch.Tensor:
        result = torch.zeros(len(self.records), NUM_CELLS, dtype=torch.bool)
        for i, r in enumerate(self.records):
            for cell in r.actors:
                result[i, cell] = True
        return result

    def at(self, tti: int) -> RPhysicalTTIRecord:
        if type(tti) is not int or not 0 <= tti < len(self.records):
            raise IndexError('No such physical TTI')
        return self.records[tti]

    @property
    def terminal(self) -> bool:
        return self.records[-1].terminated


class RPhysicalTrajectoryCollector:
    """One append per *completed* 21-cell PHY barrier, including drain steps."""
    def __init__(self):
        self._records: list[RPhysicalTTIRecord] = []

    def append(self, transition, *, actors: Mapping[int, RRecordedDecision] | None = None) -> None:
        expected = len(self._records)
        if self._records and self._records[-1].terminated:
            raise ValueError('Cannot append after a terminal physical TTI')
        if type(transition.physical_tti) is not int or transition.physical_tti != expected:
            raise ValueError(f'Expected exactly one sequential physical TTI {expected}')
        if set(transition.cells) != set(range(NUM_CELLS)):
            raise ValueError('Only a complete synchronized 21-cell transition can be recorded')
        actor_map = {} if actors is None else dict(actors)
        if any(type(c) is not int or c not in range(NUM_CELLS) for c in actor_map):
            raise ValueError('Unknown actor-controlled cell')
        for c, actor in actor_map.items():
            if not isinstance(actor, RRecordedDecision) or actor.observation.tti_index != expected:
                raise ValueError('Actor snapshot missing or from the wrong physical TTI')
            if transition.cells[c].prefix_count != STAGES:
                raise ValueError('Recorded actor must have completed exactly eight stages')
        rows = []
        for c in range(NUM_CELLS):
            tr = transition.cells[c]
            if tr.tti_index != expected or len(tr.costs) != COMPONENTS - 1:
                raise ValueError(f'Cell {c} has incorrect TTI or cost dimension')
            values = (float(tr.reward), *(float(v) for v in tr.costs))
            row = torch.tensor(values, dtype=torch.float64)
            if not bool(torch.isfinite(row).all()):
                raise ValueError('Nonfinite real physical feedback')
            if tr.terminated != transition.terminated:
                raise ValueError('Cell termination inconsistent with synchronized barrier')
            rows.append(row)
        self._records.append(RPhysicalTTIRecord(
            tti_index=expected, feedback=torch.stack(rows),
            actors=MappingProxyType(actor_map), terminated=transition.terminated,
        ))

    def freeze(self, *, require_terminal: bool = True) -> RPhysicalTrajectory:
        if not self._records:
            raise ValueError('Empty physical rollout')
        if require_terminal and not self._records[-1].terminated:
            raise ValueError('Whole-cohort rollout requires terminal drain reconciliation')
        return RPhysicalTrajectory(tuple(self._records))
