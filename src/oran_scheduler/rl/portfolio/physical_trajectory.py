"""Causal 21-cell physical-time evidence for Phase-IV S/W/X/P/T learners.

A physical TTI is one synchronized world barrier, not a portfolio construction
stage. We retain the *native* (potentially many-to-one) sampled action trace,
its frozen behavior probability and exact public replay inputs; real packet
reward and all 43 full-pool costs come solely from completed world transitions.

This is a collector and replay boundary, NOT an MPO/V-MPO/PPO/P trainer. An
independent architecture job must instantiate its own collector and simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Mapping

import torch

from oran_scheduler.rl.phase6_r_actor import RObservation
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors
from oran_scheduler.simulator.phase4_training_world import Phase4WorldState
from .world_policy import PortfolioWorldStep
from .x_actor import XPublicAux, XFullTrace
from .t_subset import THierarchicalTrace
from .common import PortfolioTrace
from .replay import replay_native_trace

NUM_CELLS = 21
COMPONENTS = 44
PREFIX_COUNTS = {'R': 8, 'S': 16, 'W': 1, 'X': 16, 'P': 16, 'T': 9}


def _tree_copy(value, device='cpu'):
    """Make detached, independent tensor snapshots even in nested dataclasses."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, copy=True).contiguous()
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{
            f.name: _tree_copy(getattr(value, f.name), device)
            for f in fields(value)
        })
    if isinstance(value, tuple):
        return tuple(_tree_copy(v, device) for v in value)
    if isinstance(value, list):
        return [_tree_copy(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _tree_copy(v, device) for k, v in value.items()}
    return value


def _genuine(trace, architecture: str) -> torch.Tensor:
    if architecture == 'R':
        return trace.legal_masks[...,1:].any(dim=(1,2))
    if architecture == 'X':
        return trace.genuine_components
    if architecture == 'T':
        n = int(trace.subset.chosen.numel())
        # Stochasticity is about OPTIONAL eligible users, not forced retries.
        k = int(trace.subset.k)
        # The selector's exact probability is non-degenerate iff 0<k<n_optional;
        # the optional mask is supplied separately in capture below.
        stage = trace.allocation_trace.legal_masks[..., 1:].any(dim=(1, 2))
        return torch.cat((stage.new_tensor([False]), stage))
    if architecture == 'W':
        return trace.legal_masks[:, 1:].any(dim=-1)  # 18 frequency decisions
    # S/P: one per conditional construction round (8 x 2).
    return trace.legal_masks[..., 1:].any(dim=(-1, -2)).flatten()


@dataclass(frozen=True)
class PortfolioRecordedDecision:
    architecture: str
    observation: RObservation
    full_public: Phase4CausalTensors
    native_trace: PortfolioTrace | THierarchicalTrace
    x_aux: XPublicAux | None
    forced_retry_ues: tuple[int, ...]
    old_logp: torch.Tensor
    old_components: torch.Tensor  # S/P[16], W[18], X[16], T[9]
    genuine: torch.Tensor
    dual_version: int
    reserved_incidence: tuple = ()

    @classmethod
    def capture(cls, *, state: Phase4WorldState,
                step: PortfolioWorldStep) -> 'PortfolioRecordedDecision':
        """Capture BEFORE stepping the PHY; never reconstruct actions afterward."""
        if not isinstance(state, Phase4WorldState) or not isinstance(step, PortfolioWorldStep):
            raise TypeError('Expected real public state and portfolio world step')
        state.require_training_ready()
        architecture = step.architecture
        if architecture not in PREFIX_COUNTS:
            raise ValueError('Unknown portfolio architecture')
        obs = step.observation
        if not isinstance(obs, RObservation):
            raise TypeError('Expected causal actor observation')
        obs.validate()
        full = state.tensors
        if (state.tti_index != obs.tti_index or full.tti_index != obs.tti_index
                or full.report_tti != obs.report_tti
                or full.radio_source_id != obs.radio_source_id):
            raise ValueError('Causal observation and public report disagree')
        physical = step.physical_action
        if physical.architecture != architecture:
            raise ValueError('Portfolio bridge architecture mismatch')
        trace = physical.native
        if architecture == 'R':
            from oran_scheduler.rl.phase6_r_actor import RTrace
            if not isinstance(trace,RTrace):
                raise TypeError('R requires native R trace')
            components=trace.stage_logp
            source=trace
        elif architecture == 'T':
            if not isinstance(trace, THierarchicalTrace):
                raise TypeError('Missing T native subset+allocator trace')
            if trace.selected_ids != tuple(u for u in obs.candidate_ids if u >= 0):
                raise ValueError('T shortlist identities changed across bridge')
            source = trace.allocation_trace
            # R's downstream trace is genuine ONLY as part of T's native trace.
            if not bool(torch.allclose(trace.logp.detach(),
                    (trace.subset.logp + source.logp).detach(), atol=1e-5)):
                raise ValueError('T selector and allocator probability mismatch')
            components = torch.cat((trace.subset.logp.reshape(1),
                                    source.stage_logp.reshape(8)))
            if step.x_aux is not None:
                raise ValueError('T cannot store X-only public inputs')
        else:
            if not isinstance(trace, PortfolioTrace):
                raise TypeError('Missing native portfolio categorical trace')
            if architecture == 'X' and not isinstance(trace, XFullTrace):
                raise TypeError('X requires native goal/bundle/residual trace')
            components = trace.component_logps.flatten()
            if architecture == 'X':
                if not isinstance(step.x_aux, XPublicAux):
                    raise ValueError('X public aux must be preserved for exact replay')
                step.x_aux.validate(obs)
            elif step.x_aux is not None:
                raise ValueError('Only X may store public completion auxiliary inputs')
            source = trace
        if source.actions.shape != source.legal_masks.shape[:-1]:
            raise ValueError('Native action/legal-mask dimensions differ')
        if source.legal_masks.dtype != torch.bool or not bool(
            source.legal_masks.gather(-1,source.actions.long().unsqueeze(-1)).all()
        ):
            raise ValueError('Native recorded action violates legality')
        if components.numel() != (8 if architecture == 'R' else 18 if architecture == 'W' else 9 if architecture == 'T' else 16):
            raise ValueError('Incorrect number of native construction components')
        if trace.logp.ndim != 0 or not bool(torch.isfinite(trace.logp)) or not bool(
                torch.isfinite(components).all()):
            raise ValueError('Nonfinite sampled native trace log probability')
        if not bool(torch.allclose(components.detach().sum(),trace.logp.detach(),atol=1e-4)):
            raise ValueError('Native component likelihoods do not sum to full trace')
        retries = tuple(int(r.ue_index) for r in state.retry_reservations)
        if len(set(retries)) != len(retries):
            raise ValueError('Duplicate public HARQ retry obligations')
        if any(u not in obs.candidate_ids for u in retries):
            raise ValueError('Missing mandatory retry in actor shortlist')
        genuine = _genuine(trace, architecture).clone()
        if architecture == 'T':
            optional = (full.ue_valid & full.eligible).clone()
            if retries: optional[list(retries)] = False
            n_optional = int(optional.sum())
            k = trace.subset.k
            genuine[0] = 0 < k < n_optional
        recorded = cls(
            architecture=architecture,observation=_tree_copy(obs),
            full_public=_tree_copy(full),native_trace=_tree_copy(trace),
            x_aux=_tree_copy(step.x_aux),forced_retry_ues=retries,
            old_logp=_tree_copy(trace.logp),old_components=_tree_copy(components),
            genuine=_tree_copy(genuine),dual_version=state.dual_version,
            reserved_incidence=tuple((r.ue_index,tuple(r.rbgs)) for r in state.retry_reservations),
        )
        if not bool(torch.isfinite(recorded.old_components).all()):
            raise ValueError('Recorded likelihood was corrupted')
        return recorded

    def replay(self, actor):
        """Differentiable native teacher-forcing on exactly the old public inputs."""
        device = next(actor.parameters()).device
        old = _tree_copy(self.native_trace, device)
        full = _tree_copy(self.full_public, device)
        obs = _tree_copy(self.observation, device)
        aux = _tree_copy(self.x_aux, device)
        return replay_native_trace(
            self.architecture, actor,
            full if self.architecture == 'T' else obs,
            old, x_aux=aux,
            required_retries=self.forced_retry_ues if self.architecture == 'T' else (),
        )


@dataclass(frozen=True)
class PortfolioPhysicalTTIRecord:
    tti_index: int
    feedback: torch.Tensor  # [21,44] from the *completed* PHY barrier
    actors: Mapping[int, PortfolioRecordedDecision]
    terminated: bool
    # [21,2,40] per-UE timely (0) and failed (1) original bytes of the same barrier; training-only credit input.
    ue_feedback: torch.Tensor | None = None


@dataclass(frozen=True)
class PortfolioPhysicalTrajectory:
    architecture: str
    records: tuple[PortfolioPhysicalTTIRecord, ...]
    initialization_feedback: torch.Tensor | None = None

    @property
    def physical_feedback(self) -> torch.Tensor:
        return torch.stack([r.feedback for r in self.records])

    @property
    def physical_ue_feedback(self) -> torch.Tensor | None:
        """[T,21,2,40] per-UE timely/failed bytes per barrier, or None if any record lacks it."""
        if any(r.ue_feedback is None for r in self.records):
            return None
        return torch.stack([r.ue_feedback for r in self.records])

    @property
    def actor_presence(self) -> torch.Tensor:
        result = torch.zeros(len(self.records), NUM_CELLS, dtype=torch.bool)
        for record in self.records:
            for cell in record.actors:
                result[record.tti_index, cell] = True
        return result

    @property
    def actor_ttis(self) -> tuple[int, ...]:
        return tuple(r.tti_index for r in self.records if r.actors)

    @property
    def terminal(self) -> bool:
        return self.records[-1].terminated


class PortfolioPhysicalTrajectoryCollector:
    """One independent architecture, one synchronized 21-cell world barrier/TTI."""
    def __init__(self, architecture: str):
        if architecture not in PREFIX_COUNTS:
            raise ValueError('Choose exactly one of S/W/X/P/T per collector')
        self.architecture = architecture
        self._records: list[PortfolioPhysicalTTIRecord] = []
        self._initialization = torch.zeros(NUM_CELLS, COMPONENTS, dtype=torch.float64)

    def append(self, transition, *,
               actors: Mapping[int, PortfolioRecordedDecision] | None = None) -> None:
        expected = len(self._records)
        if self._records and self._records[-1].terminated:
            raise ValueError('Cannot append after terminal physical TTI')
        if type(transition.physical_tti) is not int or transition.physical_tti != expected:
            raise ValueError(f'Expected exactly one sequential physical TTI {expected}')
        if set(transition.cells) != set(range(NUM_CELLS)):
            raise ValueError('Expected complete synchronized 21-cell feedback')
        actor_map = {} if actors is None else dict(actors)
        if any(type(c) is not int or not 0 <= c < NUM_CELLS for c in actor_map):
            raise ValueError('Actor controls an invalid cell')
        for cell, snapshot in actor_map.items():
            if (not isinstance(snapshot, PortfolioRecordedDecision)
                    or snapshot.architecture != self.architecture
                    or snapshot.observation.tti_index != expected):
                raise ValueError('Wrong architecture or physical TTI in recorded action')
            if transition.cells[cell].prefix_count != PREFIX_COUNTS[self.architecture]:
                raise ValueError('Physical prefix count disagrees with native architecture')
        rows = []
        ue_rows = []
        for cid in range(NUM_CELLS):
            c = transition.cells[cid]
            tim, fail = getattr(c, 'timely_by_ue', ()), getattr(c, 'failed_by_ue', ())
            ue_rows.append(torch.tensor((tim, fail), dtype=torch.float64) if len(tim) == len(fail) == 40 else None)
            if getattr(c, 'feedback_tti', None) not in (None, expected + 1):
                raise ValueError('Feedback must belong to the transition-ending boundary')
            initial = getattr(c, 'initialization_feedback', None)
            if initial is not None:
                if expected != 0 or len(initial) != COMPONENTS:
                    raise ValueError('Initialization is a separate once-only event')
                self._initialization[cid] = torch.tensor(initial, dtype=torch.float64)
            if c.tti_index != expected or len(c.costs) != COMPONENTS - 1:
                raise ValueError('Incorrect cell TTI or 43-cost dimension')
            if c.terminated != transition.terminated:
                raise ValueError('World/cell termination mismatch')
            row = torch.tensor((float(c.reward), *(float(v) for v in c.costs)),dtype=torch.float64)
            if not bool(torch.isfinite(row).all()):
                raise ValueError('World feedback contains NaN or Inf')
            rows.append(row)
        ue = torch.stack(ue_rows) if all(r is not None for r in ue_rows) else None
        self._records.append(PortfolioPhysicalTTIRecord(
            tti_index=expected,feedback=torch.stack(rows),
            actors=MappingProxyType(actor_map),terminated=transition.terminated,ue_feedback=ue,
        ))

    def freeze(self, *, require_terminal: bool = True) -> PortfolioPhysicalTrajectory:
        if not self._records:
            raise ValueError('Empty physical rollout')
        if require_terminal and not self._records[-1].terminated:
            raise ValueError('Cannot freeze unfinished cohort before ACK/deadline drain')
        return PortfolioPhysicalTrajectory(self.architecture,tuple(self._records),
                                           self._initialization.clone())
