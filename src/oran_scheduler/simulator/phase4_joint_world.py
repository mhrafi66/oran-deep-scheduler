"""Round 4 opt-in shared-clock *local* schedulers in one coupled radio world.

21 local scheduling instances may share actor weights, but choose separate
allocations. ALL final cell decisions are staged before hidden H is evaluated;
the receiver sees actual scheduled neighbor beams. PHY links are computed
before ANY packet world advances. Per-cell packet commits then occur under a
joint barrier and only the COMPLETE joint transition is returned to the caller.

This coordinator has no model/optimizer or centralized deployed actor. It
supports arbitrary BS counts for tiny tests and the configured 21-cell world.
The existing Nokia and single-cell diagnostic paths are unchanged.

WARNING: Per-cell PacketWorld.step is not transactional. An unexpected
exception after the first commit poisons this coordinator; it must be reset,
never resumed from a partially advanced joint TTI. Preflight checks remove
common invalid-action causes before commits. No rollback is promised.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from contextlib import nullcontext
from typing import Any, Mapping, Sequence

import torch

from oran_scheduler.schedulers.allocation import selected_candidates_for_rbg
from oran_scheduler.simulator.phase4_causal_phy import (
    FrozenTransmitPlan, finalize_causal_whole_grant_links,
)
from oran_scheduler.simulator.phase4_coupled_phy import (
    SilentCell, CellTransmission, decode_coupled_frozen_plans,
)
from oran_scheduler.simulator.phase4_training_world import (
    Phase4TrainingWorld, Phase4WorldState, Phase4WorldTransition,
)
from oran_scheduler.simulator.phase4_packet_world import harq_free_process
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival


@dataclass(frozen=True)
class LocalCell:
    """Stable local UE IDs map to PHYSICAL global UE indexes in Sionna H."""
    world: Phase4TrainingWorld
    global_ue_by_local: Mapping[int, int]
    link_adaptation_config: Any


@dataclass(frozen=True)
class JointWorldTransition:
    physical_tti: int
    cells: Mapping[int, Phase4WorldTransition]
    next_public: Mapping[int, Phase4WorldState | None]
    terminated: bool


class Phase4JointWorld:
    def __init__(self, cells: Mapping[int, LocalCell], *, align_grant_re: bool = False, link_rng=None):
        self.align_grant_re = align_grant_re
        self.link_rng = link_rng
        self.post_decode_observer = None
        # Optional outer-loop link adaptation (phase4_radio_fidelity.OuterLoopLA).
        # It only sees HARQ feedback after it matures in the public state.
        self.olla = None
        # Optional callback(tti, transmissions) with every cell's frozen plan,
        # e.g. so CSI-IM style reports can measure what neighbours really sent.
        self.transmission_observer = None
        # Extra keyword arguments for decode_coupled_frozen_plans (e.g. the
        # vectorized interference sum used by the realistic radio settings).
        self.decoder_options = {}
        self._prefix_decoder = None
        self.public_grant_observer = None
        # HARQ Chase combining: a retransmission is decoded with the sum of the
        # actual SINRs of all its attempts (same RBGs, rank and MCS by
        # construction). Keyed by (cell, local UE, HARQ process).
        self.harq_chase_combining = False
        self._harq_sinr = {}
        if not cells or set(cells) != set(range(len(cells))):
            raise ValueError('Provide one local scheduler for every contiguous physical cell index')
        for cid, spec in cells.items():
            if not isinstance(spec, LocalCell) or not isinstance(spec.world, Phase4TrainingWorld):
                raise TypeError('Invalid local cell environment')
            if spec.world.packet_world.origin_cell_id != cid:
                raise ValueError('Packet origin_cell_id must match local physical cell index')
            mapping = spec.global_ue_by_local
            if any(type(u) is not int or u < 0 or u >= 40 or type(g) is not int or g < 0
                   for u, g in mapping.items()) or len(set(mapping.values())) != len(mapping):
                raise ValueError('Unstable local-to-global UE index mapping')
        self.cells = dict(sorted(cells.items()))
        durations = {cell.world.config.tti_duration_s for cell in cells.values()}
        limits = {cell.world.config.total_ttis for cell in cells.values()}
        if len(durations) != 1 or len(limits) != 1:
            raise ValueError('All local schedulers must have a single physical clock/cohort')
        self._clock = None
        self._poisoned = False

    def reset(self, *, initial_arrivals: Mapping[int, Sequence[FlowPacketArrival]] | None = None,
              seeds: Mapping[int, int] | None = None) -> Mapping[int, Phase4WorldState]:
        arrivals = {} if initial_arrivals is None else dict(initial_arrivals)
        seeds = {} if seeds is None else dict(seeds)
        if not set(arrivals).issubset(self.cells) or not set(seeds).issubset(self.cells):
            raise ValueError('Unknown cell arrival/seed key')
        states = {}
        for cid, spec in self.cells.items():
            states[cid] = spec.world.reset(
                initial_arrivals=arrivals.get(cid, ()), seed=seeds.get(cid),
            )
        self._clock = 0
        self._poisoned = False
        self._harq_sinr = {}
        return MappingProxyType(states)

    @property
    def states(self) -> Mapping[int, Phase4WorldState]:
        if self._clock is None or self._poisoned:
            raise RuntimeError('Joint world not reset or poisoned by prior commit failure')
        return MappingProxyType({cid: c.world.state for cid, c in self.cells.items()})

    def _check_action(self, *, cid: int, decision: DownlinkSchedulingDecision,
                      tx: CellTransmission, tti: int) -> None:
        if not isinstance(decision, DownlinkSchedulingDecision):
            raise TypeError('Each local cell must supply its own final action')
        if tx.serving_cell_index != cid or tx.decision_tti != tti:
            raise ValueError('Cell plan index/TTI mismatch')
        allocation = decision.allocation
        used = bool((allocation.candidate_by_user_slot >= 0).any())
        if isinstance(tx, SilentCell):
            if used:
                raise ValueError('A scheduled local action cannot be marked silent')
            return
        if not isinstance(tx, FrozenTransmitPlan):
            raise TypeError('Frozen physical plan or explicit silence required')
        mapped = []
        for local in decision.queue_ue_by_candidate:
            if local not in self.cells[cid].global_ue_by_local:
                raise ValueError('Candidate UE missing stable global identity')
            mapped.append(self.cells[cid].global_ue_by_local[local])
        if tuple(mapped) != tx.candidate_ues:
            raise ValueError('Frozen physical UE mapping differs from local actor candidate mapping')
        expected = {
            r: tuple(int(i) for i in selected_candidates_for_rbg(
                allocation=allocation, rbg_index=r).tolist())
            for r in range(allocation.num_rbgs)
        }
        actual = {band.rbg_index: band.candidate_positions for band in tx.bands}
        if actual != {r: pos for r, pos in expected.items() if pos}:
            raise ValueError('Frozen beams are not the sampled local RBG allocations')
        for band in tx.bands:
            if (band.physical_ues != tuple(tx.candidate_ues[i] for i in band.candidate_positions)
                    or len(band.physical_ues) > 8
                    or not (1 <= len(band.layer_ue_position) <= 16)
                    or bool((band.layer_ue_position < 0).any())
                    or bool((band.layer_ue_position >= len(band.physical_ues)).any())):
                raise ValueError('Frozen plan layer/physical UE identity mismatch')

    @torch.no_grad()
    def step(self, *, decisions: Mapping[int, DownlinkSchedulingDecision],
             transmissions: Mapping[int, CellTransmission],
             current_h_freq: torch.Tensor,
             next_arrivals: Mapping[int, Sequence[FlowPacketArrival]] | None = None,
             prefix_counts: Mapping[int, int] | None = None,
             commit_order: Sequence[int] | None = None) -> JointWorldTransition:
        if self._clock is None or self._poisoned:
            raise RuntimeError('Joint world not reset or poisoned by previous failure')
        t = self._clock
        cells = set(self.cells)
        if set(decisions) != cells or set(transmissions) != cells:
            raise ValueError('All local schedulers must commit before any physical TTI')
        arr = {} if next_arrivals is None else dict(next_arrivals)
        counts = {} if prefix_counts is None else dict(prefix_counts)
        if not set(arr).issubset(cells) or not set(counts).issubset(cells):
            raise ValueError('Unknown cell in arrivals/prefix counts')
        order = list(sorted(cells)) if commit_order is None else list(commit_order)
        if len(order) != len(cells) or set(order) != cells:
            raise ValueError('Invalid physical cell commit permutation')
        if (current_h_freq.ndim != 7 or current_h_freq.shape[3] != len(cells)):
            raise ValueError('One physical channel realization must contain all cells')
        for cid in cells:
            if self.cells[cid].world.state.tti_index != t:
                raise RuntimeError('Cell advanced outside joint physical barrier')
            self._check_action(cid=cid, decision=decisions[cid],
                               tx=transmissions[cid], tti=t)
        # Non-CoMP model: a UE may occupy several RBGs of its serving cell
        # but must not transmit as a scheduled user in two different cells.
        active_owners = {}
        for cid, tx in transmissions.items():
            if isinstance(tx, FrozenTransmitPlan):
                for band in tx.bands:
                    for global_ue in band.physical_ues:
                        prior = active_owners.setdefault(global_ue, cid)
                        if prior != cid:
                            raise ValueError('A physical UE cannot be scheduled by multiple cells in one TTI')
        if self.transmission_observer is not None:
            self.transmission_observer(t, transmissions)
        # The only read of true current H occurs *after* collecting every
        # local actor action and its report-based frozen beam.
        if self._prefix_decoder is not None:
            received = self._prefix_decoder(transmissions=transmissions, current_h_freq=current_h_freq,
                                            physical_tti=t)
        else:
            received = decode_coupled_frozen_plans(transmissions=transmissions, current_h_freq=current_h_freq,
                                                   physical_tti=t, **self.decoder_options)
        links = {}
        # OLLA offsets used in this TTI, per cell and candidate (for diagnostics).
        self.last_olla_offsets = {}
        for cid, tx in transmissions.items():
            if isinstance(tx, SilentCell):
                links[cid] = {}
                continue
            decision = decisions[cid]
            retries = self.cells[cid].world.state.retry_reservations
            forced = {}
            process_of = {}
            for retry in retries:
                if retry.ue_index in decision.queue_ue_by_candidate:
                    candidate = decision.queue_ue_by_candidate.index(retry.ue_index)
                    forced[candidate] = retry.mcs_index
                    process_of[candidate] = retry.process_id
            combining = {}
            if self.harq_chase_combining:
                public = self.cells[cid].world.state.packets
                for k, ue in enumerate(decision.queue_ue_by_candidate):
                    if ue >= 0 and k not in process_of:
                        process_of[k] = harq_free_process(public, ue)
                prior = {k: self._harq_sinr.get((cid, decision.queue_ue_by_candidate[k], process_of[k]))
                         for k in forced}
                combining = dict(prior_actual_sinr_by_candidate={k: v for k, v in prior.items() if v is not None},
                                 actual_sinr_out={})
            offsets = None
            if self.olla is not None:
                offsets = {k: self.olla.offset(cid, local)
                           for k, local in enumerate(decision.queue_ue_by_candidate) if k not in forced}
                self.last_olla_offsets[cid] = offsets
            with self.link_rng(cid, t) if self.link_rng is not None else nullcontext():
                links[cid] = finalize_causal_whole_grant_links(
                    plan=tx, outcome=received[cid],
                    config=self.cells[cid].link_adaptation_config,
                    forced_mcs_by_candidate=forced,
                    **({} if offsets is None else {'sinr_offset_db_by_candidate': offsets}),
                    **({'grant_data_re_per_prb': self.cells[cid].world.grants.region.data_re_per_prb}
                       if self.align_grant_re else {}),
                    **combining,
                )
            if combining:
                for k, sinr in combining['actual_sinr_out'].items():
                    if process_of.get(k) is not None:
                        self._harq_sinr[(cid, decision.queue_ue_by_candidate[k], process_of[k])] = sinr
        if self.post_decode_observer is not None:
            for cid, tx in transmissions.items():
                if isinstance(tx, FrozenTransmitPlan):
                    self.post_decode_observer(cid, tx, received[cid], links[cid], self.cells[cid].world.state.retry_reservations)
        if self.public_grant_observer is not None:
            # Transmitter-known grant headers only. SINR and actual error
            # probabilities are receiver-side quantities and do not enter P.
            headers={c:{k:(v.candidate_index, v.assigned_rbgs, v.mcs_index, v.num_layers)
                        for k,v in cell_links.items()} for c,cell_links in links.items()}
            self.public_grant_observer(t,headers)
        return self._commit_links(t,cells,order,decisions,arr,counts,links)

    def _commit_links(self,t,cells,order,decisions,arr,counts,links):
        # Pre-computed from one shared H, these links cannot depend on the
        # sequential packet-world commit order. Never expose partial results.
        original = {cid: self.cells[cid].world.link_provider for cid in cells}
        output = {}
        try:
            for cid in order:
                world = self.cells[cid].world
                world.link_provider = lambda public, dec, retry, cid=cid: links[cid]
                output[cid] = world.step(
                    decision=decisions[cid], next_arrivals=arr.get(cid, ()),
                    prefix_count=counts.get(cid, 0),
                )
        except Exception:
            self._poisoned = True
            raise
        finally:
            for cid in cells:
                self.cells[cid].world.link_provider = original[cid]
        self._clock += 1
        next_public = {cid: output[cid].next_state for cid in cells}
        if self.olla is not None:
            for cid in order:
                state = next_public[cid]
                if state is not None:
                    self.olla.update(state.packets.arrived_feedback)
        terminal = all(tr.terminated for tr in output.values())
        if terminal != any(tr.terminated for tr in output.values()):
            self._poisoned = True
            raise RuntimeError('Partial joint terminal; inconsistent cell horizons')
        return JointWorldTransition(
            physical_tti=t, cells=MappingProxyType(output),
            next_public=MappingProxyType(next_public), terminated=terminal,
        )
