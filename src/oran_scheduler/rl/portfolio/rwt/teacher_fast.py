"""Exact fast MU PF-Greedy SDS teacher for R/W/T (opt-in; reference: rwt/teacher.py, unchanged).

Same algorithm, same floating-point operations, fewer host round trips. Per teacher call and cell:

* Everything the reference re-derives inside every MU prediction but that depends only on the cell's published report,
  shortlist and geometry is checked/derived ONCE: report tensor validation (types, ranks, shapes, devices, finiteness,
  complex dtype), candidate identities, RBG spans, alpha / power / noise scalars as device tensors created with the
  reference's own torch.as_tensor calls. Cache scope: one teacher_actions_fast call for one cell (nothing survives the
  call; no reuse across TTIs, cells or channel states).
* One MU prediction (reference: score() -> freeze_transmitter_from_report(single-band allocation) -> FrozenRBG ->
  log2 rate) executes exactly the reference's tensor operations for the one non-empty band, in the same order: layer
  gather from the published effective channels, optional DFT public beams for missing edges, Sionna RZF
  (rzf_precoding_matrix with the same alpha tensor and precision), the post-precoder MRC SINR (verbatim operation
  sequence of evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc), the missing-layer zeroing, then
  log2(1+sinr).mean(0).sum(0)*30000 and the per-UE sums. Host-decidable selections use host copies of the same values
  (boolean masks -> contiguous slices / host lists). Validation predicates that depend on computed values (finite RZF,
  positive norms/denominators, finite nonnegative SINR) become device flags.
* PF-Greedy SDS: candidate sets are host lists; within one user slot every candidate is scored independently of the
  others exactly as in the reference (the reference's evaluations within a slot do not interact), then ONE device->host
  read of the slot's rates, PF sums and flags selects the winner with the reference's comparison rules
  (skip rate <= current + epsilon; first strictly greater PF sum wins). Evaluation counts are identical.
* Any failing flag or precondition re-runs the ORIGINAL teacher_actions for the whole call (identical result/exception).
"""
from __future__ import annotations

import torch
from dataclasses import replace  # noqa: F401  (kept for parity with the reference module's namespace)

from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.schedulers.allocation import CellAllocation, NO_ALLOCATION
from oran_scheduler.schedulers.pf_greedy_sds import (PFGreedySDSConfig, PFGreedyRBGScore, PFGreedySDSResult,
                                                     validate_pf_greedy_initial_allocation)
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from . import teacher as _ref
from .teacher import su_new_data_allocation, allocation_labels


DEBUG_SLOTS = None        # set to a list to record (rates, pf_sums, required, winner) per SDS slot (tests only)


class _Fallback(Exception):
    """Raised internally when the exact fast path must defer to the reference teacher."""


class _CellPredictor:
    """Exact single-band MU prediction for one cell within one teacher call (all caches die with the object)."""

    def __init__(self, world, c, obs, ids, mapping, rates, state):
        from oran_scheduler.simulator.phase4_frequency_geometry import resolve_sc_spans
        r = world.radio
        report = r.report
        snap, eff, rank = report.csi_snapshot, report.effective_channels, report.recommended_rank
        # ---- invariant preconditions of freeze_transmitter_from_report (else: reference raises / decides) ----
        rt, dt_ = state.tensors.report_tti, state.tti_index
        if type(rt) is not int or type(dt_) is not int or not 0 <= rt <= dt_:
            raise _Fallback('report tti')
        if type(r.geometry.nominal_sc_per_rbg) is not int or r.geometry.nominal_sc_per_rbg < 1 or type(c) is not int:
            raise _Fallback('geometry')
        for v in (r.power, r.noise):
            if isinstance(v, bool) or not isinstance(v, (float, int)) or not float(v) > 0 or float(v) != float(v) or float(v) == float('inf'):
                raise _Fallback('power/noise')
        if any(not isinstance(x, torch.Tensor) for x in (snap, eff, rank)) or snap.ndim != 5 or eff.ndim != 5 or rank.ndim != 2:
            raise _Fallback('report tensors')
        if snap.shape[:3] != eff.shape[:3] or snap.shape[:2] != rank.shape or snap.shape[2] != 18 or eff.shape[3] != 2 \
                or snap.shape[-1] != eff.shape[-1]:
            raise _Fallback('report shapes')
        if not torch.is_complex(snap) or not torch.is_complex(eff):
            raise _Fallback('report dtype')
        spans = resolve_sc_spans(18, r.geometry.nominal_sc_per_rbg, r.geometry.sc_spans)
        if r.geometry.sc_spans is not None and getattr(report, 'rbg_subcarrier_spans', None) != spans:
            raise _Fallback('spans')
        self.physical = [mapping[u] for u in ids]
        if any(g < 0 or g >= snap.shape[1] for g in self.physical) or len(set(self.physical)) != len(self.physical):
            raise _Fallback('candidate identities')
        dev = snap.device
        if eff.device != dev or rank.device != dev or str(obs.ue.device) != str(dev):
            raise _Fallback('devices')
        finite = torch.stack((torch.isfinite(snap).all(), torch.isfinite(eff).all(), torch.isfinite(rank).all()))
        if not bool(finite.all()):
            raise _Fallback('nonfinite report')
        # ---- host copies of the shortlist observation (same values the reference reads on device) ----
        self.avail = (obs.rbg[:, 2] > .5).tolist()
        self.eligible = obs.eligible.tolist()
        self.ranks = obs.ranks.tolist()
        self.edge_valid = obs.edge_valid.tolist()
        self.snap, self.eff, self.dev = snap, eff, dev
        self.p, self.n = float(r.power), float(r.noise)
        self.i_floor = 0.0                                   # teacher passes no reported_interference_w
        self.spans = spans
        self.num_tx = snap.shape[-1]
        self.zero_scalar = rates.new_zeros(())
        self.rates = rates
        self._alpha = {}
        # torch.as_tensor(...) calls exactly as in evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc
        self.total_tx_power = torch.as_tensor(self.p, dtype=snap.real.dtype, device=dev)
        self.noise_power = torch.as_tensor(self.n, dtype=snap.real.dtype, device=dev)
        self.flags = []

    def alpha_tensor(self, nl):
        a = self._alpha.get(nl)
        if a is None:
            alpha = float(nl) * (self.n + self.i_floor) / self.p           # reference: Python float
            a = (alpha, torch.as_tensor(alpha, dtype=self.eff.real.dtype, device=self.dev))   # compute_rzf_matrix
            self._alpha[nl] = a
        return a

    def score(self, selected, band):
        """Exact equivalent of rwt/teacher.py score(selected, band); selected = tuple of candidate positions."""
        sel = list(selected)
        if not self.avail[band] or not all(self.eligible[u] for u in sel):
            return PFGreedyRBGScore(self.rates.new_zeros(()), self.rates.new_zeros(len(sel)))
        if sum(self.ranks[u] for u in sel) > 16:
            return PFGreedyRBGScore(self.rates.new_zeros(()), self.rates.new_zeros(len(sel)))
        return self._predict(sel, band)

    def _predict(self, sel, r):
        from sionna.phy.mimo.precoding import rzf_precoding_matrix
        dev, snap, eff = self.dev, self.snap, self.eff
        phys = [self.physical[u] for u in sel]
        ue_layer, local_layer = [], []
        for j, u in enumerate(sel):
            for l in range(self.ranks[u]):                   # rank in {1,2}; nonzero() row-major order
                ue_layer.append(j); local_layer.append(l)
        nl = len(ue_layer)
        if nl > self.num_tx:                                 # compute_rzf_matrix raises here in the reference
            raise _Fallback('streams exceed TX antennas')
        missing = [not self.edge_valid[u][r] for u in sel]
        idx = torch.tensor([phys[j] for j in ue_layer] + local_layer + phys, dtype=torch.long, device=dev)
        pl, ll, pu = idx[:nl], idx[nl:2 * nl], idx[2 * nl:]
        layer_eff = eff[0, pl, r, ll]                        # == eff[b, physical, r][ue_layer, local_layer]
        public_beams = None
        any_missing = any(missing)
        if any_missing:
            num_tx = self.num_tx
            miss_t = torch.tensor(missing, dtype=torch.bool, device=dev)
            ue_layer_t = torch.tensor(ue_layer, dtype=torch.long, device=dev)
            physical = pu
            antenna = torch.arange(num_tx, device=dev)
            slots = (2 * physical[ue_layer_t] + ll) % num_tx
            phases = 2 * torch.pi * slots[:, None] * antenna[None, :] / num_tx
            public_beams = torch.polar(torch.ones_like(phases), phases).to(snap.dtype) / num_tx**.5
            layer_eff = torch.where(miss_t[ue_layer_t, None], public_beams.conj() * ((self.n + self.i_floor) / self.p)**.5, layer_eff)
        alpha, alpha_t = self.alpha_tensor(nl)
        W = rzf_precoding_matrix(layer_eff, alpha=alpha_t, precision='single')   # == compute_rzf_matrix(...)
        if public_beams is not None:
            W = torch.where(miss_t[ue_layer_t][None, :], public_beams.T, W)
        self.flags.append(torch.isfinite(W).all())
        reported_snap = snap[0, pu, r]
        if any_missing:
            reported_snap = torch.where(miss_t[:, None, None], torch.zeros_like(reported_snap), reported_snap)
            reported_snap = reported_snap.clone()
            for layer in [i for i, j in enumerate(ue_layer) if missing[j]]:
                reported_snap[ue_layer[layer], local_layer[layer]] = public_beams[layer].conj()
            layer_snap = reported_snap[ue_layer_t]
        else:
            layer_snap = snap[0, pl, r]                      # == reported_snap[ue_layer]
        sc_start, sc_stop = self.spans[r]
        band_width = sc_stop - sc_start
        layer_h = layer_snap[None, None, :, :, :].expand(1, band_width, -1, -1, -1)
        sinr = self._sinr(layer_h, W)
        if public_beams is not None:
            sinr[..., miss_t[ue_layer_t]] = 0
        self.flags.append(torch.isfinite(sinr).all() & ~(sinr < 0).any())
        per_layer = torch.log2(1 + sinr).mean(0).sum(0) * 30000.
        per_ue, start = [], 0
        for j, u in enumerate(sel):                          # == per_layer[layer_ue_position == j].sum()
            stop = start + self.ranks[u]
            per_ue.append(per_layer[start:stop].sum())
            start = stop
        per_ue = torch.stack(per_ue)
        return PFGreedyRBGScore(per_ue.sum(), per_ue)

    def _sinr(self, layer_physical_channel, precoding_matrix):
        """Verbatim operation sequence of evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc (no covariance);
        its raising checks become device flags."""
        num_layers = layer_physical_channel.shape[-3]
        precoded_spatial_channel = torch.matmul(layer_physical_channel, precoding_matrix)
        desired_spatial_channel = torch.diagonal(precoded_spatial_channel, dim1=-3, dim2=-1).movedim(-1, -2)
        desired_norm = torch.linalg.vector_norm(desired_spatial_channel, dim=-1, keepdim=True)
        self.flags.append(~(desired_norm <= 0).any())
        mrc_combiner = desired_spatial_channel / desired_norm
        combined_channel = torch.einsum("...lr,...lrj->...lj", mrc_combiner.conj(), precoded_spatial_channel)
        per_layer_power = self.total_tx_power / float(num_layers)
        stream_power_shape = layer_physical_channel.shape[:-3] + (num_layers,)
        stream_power_w = torch.broadcast_to(per_layer_power, stream_power_shape)
        combined_power = torch.abs(combined_channel) ** 2
        combined_power = combined_power * stream_power_w.unsqueeze(-2)
        desired_power = torch.diagonal(combined_power, dim1=-2, dim2=-1)
        total_serving_power = combined_power.sum(dim=-1)
        intra_cell_interference_power = total_serving_power - desired_power
        noise_power = torch.broadcast_to(self.noise_power, stream_power_shape)
        inter_cell_interference_power = torch.zeros_like(desired_power)
        denominator = intra_cell_interference_power + inter_cell_interference_power + noise_power
        self.flags.append(~(denominator <= 0).any())
        return desired_power / denominator


def _pf_sum(score, sel_t, averages, eps):
    """compute_pf_sum arithmetic (shape checks hold by construction)."""
    denominators = torch.clamp(averages[sel_t], min=eps)
    return (score.selected_candidate_rate_bps / denominators).sum()


def run_pf_greedy_sds(initial_allocation, num_candidates, past_average_throughput, score_rbg, config,
                      candidate_valid_mask=None):
    """Exact PF-Greedy SDS with host-side candidate bookkeeping; score_rbg takes a TUPLE of candidate positions.

    Decisions, allocation tensor, evaluation count, per-RBG rate and PF-sum tensors equal the reference
    (schedulers/pf_greedy_sds.run_pf_greedy_sds) for the same score function."""
    validate_pf_greedy_initial_allocation(allocation=initial_allocation, num_candidates=num_candidates)
    if tuple(past_average_throughput.shape) != (num_candidates,) or config.improvement_epsilon_bps < 0.0 \
            or config.pf_denominator_epsilon <= 0.0:
        raise _Fallback('sds config')
    actions = initial_allocation.candidate_by_user_slot.clone()
    device = actions.device
    host = actions.tolist()
    valid = [True] * num_candidates if candidate_valid_mask is None else [bool(v) for v in candidate_valid_mask.tolist()]
    init_sel = [v for row in host for v in row if v != NO_ALLOCATION]
    if any(not valid[v] for v in init_sel):
        raise _Fallback('invalid initial candidate')
    if bool((past_average_throughput < 0).any()):
        raise _Fallback('negative averages')
    num_slots, num_rbgs = len(host), len(host[0])
    rbg_rate_bps = torch.zeros(num_rbgs, dtype=torch.float32, device=device)
    rbg_pf_sum = torch.zeros(num_rbgs, dtype=torch.float32, device=device)
    eps, eps_rate = config.pf_denominator_epsilon, config.improvement_epsilon_bps
    pos_t = torch.arange(num_candidates, device=device)
    n_eval = 0
    for r in range(num_rbgs):
        cur = [host[s][r] for s in range(num_slots) if host[s][r] != NO_ALLOCATION]
        if not cur:
            continue
        pred = getattr(score_rbg, '__self__', None)
        if pred is not None and hasattr(pred, 'new_slot'):
            pred.new_slot()
        cs = score_rbg(tuple(cur), r); n_eval += 1
        current_rate = torch.as_tensor(cs.total_rate_bps, dtype=torch.float32, device=device)
        current_pf = (pred.pf_out.pop(id(cs)) if pred is not None and getattr(pred, 'pf_out', None) and id(cs) in pred.pf_out
                      else _pf_sum(cs, pos_t[cur], past_average_throughput, eps))
        rbg_rate_bps[r] = current_rate
        rbg_pf_sum[r] = current_pf
        for slot in range(1, num_slots):
            cand = [c for c in range(num_candidates) if valid[c] and c not in cur]
            if not cand:
                break
            scores, rates, pfs = [], [], []
            for c in cand:
                tent = cur + [c]
                s = score_rbg(tuple(tent), r); n_eval += 1
                rates.append(torch.as_tensor(s.total_rate_bps, dtype=torch.float32, device=device))
                pred = getattr(score_rbg, '__self__', None)
                pfs.append(pred.pf_out.pop(id(s)) if pred is not None and getattr(pred, 'pf_out', None) and id(s) in pred.pf_out
                           else _pf_sum(s, pos_t[tent], past_average_throughput, eps))
                scores.append(s)
            required = current_rate + eps_rate
            flags = getattr(score_rbg, '__self__', None)
            fl = torch.stack(flags.flags).all().reshape(1).to(torch.float32) if flags is not None and flags.flags else \
                torch.ones(1, dtype=torch.float32, device=device)
            pack = torch.cat((torch.stack(rates), torch.stack(pfs), required.reshape(1), fl)).tolist()   # ONE sync / slot
            if flags is not None:
                flags.flags.clear()
                if hasattr(flags, 'new_slot'):
                    flags.new_slot()
            k = len(cand)
            if pack[-1] != 1.0:
                raise _Fallback('device flag')
            req = pack[2 * k]
            best = None
            for i in range(k):
                if pack[i] <= req:                           # reference: tentative_rate <= required_rate -> skip
                    continue
                if best is None or pack[k + i] > pack[k + best]:
                    best = i
            if DEBUG_SLOTS is not None:
                DEBUG_SLOTS.append((pack[:k], pack[k:2 * k], req, best))
            if best is None:
                break
            c = cand[best]
            host[slot][r] = c
            actions[slot, r] = c
            cur = cur + [c]
            current_rate = rates[best]
            current_pf = pfs[best]
            rbg_rate_bps[r] = current_rate
            rbg_pf_sum[r] = current_pf
    flags = getattr(score_rbg, '__self__', None)
    if flags is not None and flags.flags:
        ok = bool(torch.stack(flags.flags).all()); flags.flags.clear()
        if not ok:
            raise _Fallback('device flag')
    return PFGreedySDSResult(allocation=CellAllocation(candidate_by_user_slot=actions), rbg_rate_bps=rbg_rate_bps,
                             rbg_pf_sum=rbg_pf_sum, num_phy_evaluations=n_eval)


@torch.no_grad()
def teacher_actions_fast(world, architecture, *, mu=True, shortlist_only=False):
    """Drop-in for rwt/teacher.teacher_actions: identical labels and stats, exact arithmetic, fewer host syncs."""
    try:
        return _teacher_actions_fast(world, architecture, mu=mu, shortlist_only=shortlist_only)
    except _Fallback:
        return _ref.teacher_actions(world, architecture, mu=mu, shortlist_only=shortlist_only)


def _teacher_actions_fast(world, architecture, *, mu=True, shortlist_only=False, graph=False):
    # Verbatim rwt/teacher.teacher_actions control flow; only the MU branch's scorer and SDS loop differ.
    if getattr(world.radio, 'interference', None) is not None:
        # The fast scorer hard-codes a zero interference floor; measured
        # interference (RadioFidelity.interference_aware_csi) uses the reference.
        raise _Fallback()
    if shortlist_only and architecture != 'T': raise ValueError('PF shortlist control is T-only')
    result, stats = {}, dict(reported_group_evaluations=0)
    for c in range(world.p.active_cells):
        state, rates, ranking = world.policy_inputs(c)
        ids = tuple(shortlist_with_required_retries(state, ranking))
        if architecture == 'T': ids = tuple(sorted(ids))
        if shortlist_only:
            optional = torch.zeros(40, dtype=torch.bool, device=world.device)
            if ids: optional[list(ids)] = True
            for reservation in state.retry_reservations: optional[reservation.ue_index] = False
            result[c] = dict(subset=optional, allocation_actions=None)
            continue
        obs = from_phase4(state.tensors, ids).to(world.device)
        allowed = torch.zeros(world.p.users, dtype=torch.bool, device=world.device)
        if ids: allowed[list(ids)] = True
        physical = su_new_data_allocation(public=state.packets,
            eligible=allowed & state.tensors.eligible[:world.p.users].to(world.device),
            rates=rates, history=world.pf[c], reservations=state.retry_reservations)
        matrix = torch.full_like(physical, -1)
        for pos, u in enumerate(ids): matrix[physical == u] = pos
        for reservation in state.retry_reservations: matrix[:, list(reservation.rbgs)] = -1
        if mu and bool((matrix >= 0).any()):
            mapping = world.net.cells[c].global_ue_by_local
            averages = rates.new_tensor([max(world.pf[c].floor, world.pf[c].averages[u]) for u in ids])
            if graph and torch.device(world.device).type == 'cuda':
                predictor = _GraphCellPredictor(world, c, obs, ids, mapping, rates, state, averages)
            else:
                predictor = _CellPredictor(world, c, obs, ids, mapping, rates, state)
            grown = run_pf_greedy_sds(CellAllocation(matrix), len(ids), averages, predictor.score, PFGreedySDSConfig(),
                                      candidate_valid_mask=obs.eligible[:len(ids)])
            matrix = grown.allocation.candidate_by_user_slot
            stats['reported_group_evaluations'] += grown.num_phy_evaluations
        labels = allocation_labels(matrix, architecture)
        if architecture == 'T':
            optional = torch.zeros(40, dtype=torch.bool, device=world.device)
            if ids: optional[list(ids)] = True
            for reservation in state.retry_reservations: optional[reservation.ue_index] = False
            labels = dict(subset=optional, allocation_actions=labels)
        result[c] = labels
    return result, stats


# ======================================================================================================================
# Opt-in CUDA-graph MU predictor (mode='graph'). Same mathematics and the same operations as _CellPredictor._predict,
# with every data-dependent branch expressed as an exact masked select:
#   * public beams for missing edges are always computed; torch.where(mask, beam, x) returns x bit-for-bit where the
#     mask is False, so the no-missing case equals the reference's skipped branch;
#   * the reference's per-missing-layer row assignments become one masked row write (rows of non-missing layers are
#     written back with their own values);
#   * predicted_sinr[..., missing_layer] = 0 becomes where(missing_layer, 0, sinr) (+0.0 either way);
#   * per-UE sums per_layer[ue==j].sum() become a [n,2] table (absent second layer = +0.0) summed over 2 entries:
#     l0 + 0.0 == l0 and l0 + l1 is a single addition, so the sums are bit-identical.
# Graphs are keyed by (num_ues, num_layers, band_width) and read report data from static buffers that are refreshed
# (D2D copy) at the start of EVERY teacher call: graph structure is cached, physical data never is.
# ======================================================================================================================
class _GraphBank:
    def __init__(self, snap, eff, n_cand_max=10):
        dev = snap.device
        self.dev = dev
        self.snap = torch.empty_like(snap)
        self.eff = torch.empty_like(eff)
        self.maxl = 16
        self.idx = torch.zeros(5 * self.maxl + 1, dtype=torch.long, device=dev)
        self.miss = torch.zeros(self.maxl, dtype=torch.bool, device=dev)
        self.avg = torch.zeros(n_cand_max, dtype=torch.float32, device=dev)
        self.antenna = torch.arange(snap.shape[-1], device=dev)
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stage_i = torch.empty((n_cand_max + 1, 5 * self.maxl + 1), dtype=torch.long, pin_memory=True)
        self.stage_m = torch.empty((n_cand_max + 1, self.maxl), dtype=torch.bool, pin_memory=True)
        self.shape_key = (tuple(snap.shape), tuple(eff.shape), snap.dtype, eff.dtype, str(dev))

    def refresh(self, snap, eff):
        self.snap.copy_(snap)
        self.eff.copy_(eff)


_BANKS = {}


class _GraphCellPredictor(_CellPredictor):
    def __init__(self, world, c, obs, ids, mapping, rates, state, averages):
        super().__init__(world, c, obs, ids, mapping, rates, state)
        bank = _BANKS.get(self.dev)
        key = (tuple(self.snap.shape), tuple(self.eff.shape), self.snap.dtype, self.eff.dtype, str(self.dev))
        if bank is None or bank.shape_key != key:
            bank = _BANKS[self.dev] = _GraphBank(self.snap, self.eff)
        if getattr(world, '_teacher_fast_refreshed', None) != (id(self.snap), id(self.eff), state.tti_index):
            bank.refresh(self.snap, self.eff)                # fresh physical data for this TTI / report
            world._teacher_fast_refreshed = (id(self.snap), id(self.eff), state.tti_index)
        # Every tensor a captured graph reads must outlive the predictor: scalars live in the bank (created with the
        # reference's own torch.as_tensor calls); a change of power/noise discards all graphs.
        if getattr(bank, 'pn', None) != (self.p, self.n, self.i_floor):
            bank.graphs.clear()
            bank.pn = (self.p, self.n, self.i_floor)
            bank.total_tx_power, bank.noise_power, bank.alpha = self.total_tx_power, self.noise_power, {}
        self.total_tx_power, self.noise_power, self._alpha = bank.total_tx_power, bank.noise_power, bank.alpha
        self.bank = bank
        self.n_ids = len(ids)
        bank.avg[:self.n_ids].copy_(averages)
        self.stage_row = 0
        self.eps = PFGreedySDSConfig().pf_denominator_epsilon
        self.pf_out = {}

    def new_slot(self):
        self.stage_row = 0

    def _body(self, n, nl, bw):
        bank = self
        b = self.bank
        eps = self.eps
        p, nn, i_floor = self.p, self.n, self.i_floor

        def body():
            from sionna.phy.mimo.precoding import rzf_precoding_matrix
            idx = b.idx
            pl, ll, pu, ul, pos = idx[:nl], idx[nl:2 * nl], idx[2 * nl:2 * nl + n], idx[2 * nl + n:3 * nl + n], \
                idx[3 * nl + n:3 * nl + 2 * n]
            r_t = idx[3 * nl + 2 * n:3 * nl + 2 * n + 1]
            miss_ue = b.miss[:n]
            miss_layer = miss_ue[ul]
            num_tx = b.snap.shape[-1]
            layer_eff = b.eff[0, pl, r_t, ll]
            slots = (2 * pu[ul] + ll) % num_tx
            phases = 2 * torch.pi * slots[:, None] * b.antenna[None, :] / num_tx
            public_beams = torch.polar(torch.ones_like(phases), phases).to(b.snap.dtype) / num_tx**.5
            layer_eff = torch.where(miss_layer[:, None], public_beams.conj() * ((nn + i_floor) / p)**.5, layer_eff)
            alpha, alpha_t = bank.alpha_tensor(nl)
            W = rzf_precoding_matrix(layer_eff, alpha=alpha_t, precision='single')
            W = torch.where(miss_layer[None, :], public_beams.T, W)
            f1 = torch.isfinite(W).all()
            reported_snap = b.snap[0, pu, r_t]
            reported_snap = torch.where(miss_ue[:, None, None], torch.zeros_like(reported_snap), reported_snap)
            reported_snap = reported_snap.clone()
            reported_snap[ul, ll] = torch.where(miss_layer[:, None], public_beams.conj(), reported_snap[ul, ll])
            layer_h = reported_snap[ul][None, None, :, :, :].expand(1, bw, -1, -1, -1)
            fl = []
            saved, bank.flags = bank.flags, fl
            sinr = bank._sinr(layer_h, W)
            bank.flags = saved
            sinr = torch.where(miss_layer, torch.zeros_like(sinr), sinr)
            f2 = torch.isfinite(sinr).all() & ~(sinr < 0).any()
            per_layer = torch.log2(1 + sinr).mean(0).sum(0) * 30000.
            table = torch.zeros((n, 2), dtype=per_layer.dtype, device=per_layer.device)
            table[ul, ll] = per_layer
            per_ue = table.sum(-1)
            total = per_ue.sum()
            pf = (per_ue / torch.clamp(b.avg[pos], min=eps)).sum()
            flag = torch.stack([f1, f2] + fl).all()
            return per_ue, total, pf, flag
        return body

    def _graph(self, n, nl, bw):
        key = (n, nl, bw)
        g = self.bank.graphs.get(key)
        if g is None:
            body = self._body(n, nl, bw)
            side = torch.cuda.Stream(self.dev)
            side.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    body()
            torch.cuda.current_stream(self.dev).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.bank.pool):
                out = body()
            g = self.bank.graphs[key] = (graph, out)
        return g

    def _predict(self, sel, r):
        n = len(sel)
        ul, ll = [], []
        for j, u in enumerate(sel):
            for l in range(self.ranks[u]):
                ul.append(j); ll.append(l)
        nl = len(ul)
        if nl > self.num_tx:
            raise _Fallback('streams exceed TX antennas')
        phys = [self.physical[u] for u in sel]
        vals = [phys[j] for j in ul] + ll + phys + ul + list(sel) + [r]
        row = self.stage_row; self.stage_row += 1
        b = self.bank
        b.stage_i[row, :len(vals)] = torch.tensor(vals, dtype=torch.long)
        b.stage_m[row, :n] = torch.tensor([not self.edge_valid[u][r] for u in sel], dtype=torch.bool)
        b.idx[:len(vals)].copy_(b.stage_i[row, :len(vals)], non_blocking=True)
        b.miss[:n].copy_(b.stage_m[row, :n], non_blocking=True)
        sc_start, sc_stop = self.spans[r]
        graph, (per_ue, total, pf, flag) = self._graph(n, nl, sc_stop - sc_start)
        graph.replay()
        per_ue, total, pf = per_ue.clone(), total.clone(), pf.clone()
        self.flags.append(flag.clone())
        s = PFGreedyRBGScore(total, per_ue)
        self.pf_out[id(s)] = pf
        return s


def _pf_sum_graph(score, sel_t, averages, eps, predictor):
    pf = predictor.pf_out.pop(id(score), None)
    return pf if pf is not None else _pf_sum(score, sel_t, averages, eps)


@torch.no_grad()
def teacher_actions_graph(world, architecture, *, mu=True, shortlist_only=False):
    """OPT-IN CUDA-graph variant of teacher_actions_fast (CUDA worlds only); falls back exactly like the eager path."""
    try:
        return _teacher_actions_fast(world, architecture, mu=mu, shortlist_only=shortlist_only, graph=True)
    except _Fallback:
        return _ref.teacher_actions(world, architecture, mu=mu, shortlist_only=shortlist_only)
