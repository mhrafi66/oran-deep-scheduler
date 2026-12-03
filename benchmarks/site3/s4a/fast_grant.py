"""Stage 4a, workstream A: OPT-IN faster site grant path (frozen source trees untouched; nothing is monkeypatched globally
unless a harness asks for it).

1. site_report(report, site_ues): the site's OWN published report rows (UE axis 1) staged once per slot in pinned host
   memory and copied with one non_blocking transfer per field. For site 0 the site's UEs are global IDs 0..119, a prefix,
   so every global UE index used by the bridge, the plan (physical_ues) and the downstream decoder is unchanged.
   Each site UE row is that UE's complete published report (serving-cell channel, ranks, combiners); remote UEs' rows are
   never read by the site's grant path (Stage 3f boundary test: remote rows randomised -> grants bitwise identical).
2. freeze_fast(**same kwargs as freeze_transmitter_from_report): the SAME per-RBG numerical calls on identically shaped
   inputs (Sionna RZF via compute_rzf_matrix, post-precoder-MRC SINR on the band-width-expanded reported snapshot), so
   precoders / predicted SINRs are produced by the same kernels. What changes:
   * report-wide invariant checks (ranks/shapes/complex/finite over every UE row of csi_snapshot and effective_channels)
     run ONCE per published report tensor pair (cache keyed by tensor identity + version counter); the bridge rebuilds a
     report object per cell only to override HARQ ranks, so rank checks still run per call;
   * per-call checks on CHANGING inputs are all retained: scalar args, allocation validity, <=8 UEs/RBG, 18 RBGs, geometry,
     candidate identity range/uniqueness/device, selected ranks in {1,2}, <=16 streams, RZF/SINR shape, finiteness and
     non-negativity (accumulated as device flags, checked once at the end -> same exception types/messages);
   * host bookkeeping in one transfer (allocation, candidates, selected ranks) instead of per-RBG .item()/.tolist() syncs;
   * value-preserving no-ops skipped: torch.where(missing, 0, x) when no edge is missing (returns x's values exactly).
"""
from __future__ import annotations
from dataclasses import replace
from math import isfinite
import torch
from oran_scheduler.schedulers.allocation import CellAllocation, validate_cell_allocation
from oran_scheduler.simulator import phase4_causal_phy as CP
from oran_scheduler.simulator.phase4_causal_phy import FrozenRBG, FrozenTransmitPlan, _finite_positive, _rzf, _receive_sinr
from oran_scheduler.simulator.phase4_frequency_geometry import resolve_sc_spans

_UE_FIELDS = ('csi_snapshot', 'recommended_rank', 'singular_values', 'rx_combiners', 'precoder_directions', 'effective_channels', 'layer_valid_mask')
STATS = dict(report_validations=0, report_cache_hits=0, calls=0)
NOSYNC = False          # opt-in: sync-free exact ports of the RZF wrapper and post-MRC SINR (deferred device checks)


def _rzf_nosync(eff, alpha, flags):
    """compute_rzf_matrix minus its host synchronisations: same Sionna rzf_precoding_matrix call, same arguments."""
    from sionna.phy.mimo.precoding import rzf_precoding_matrix
    if eff.ndim < 2:
        raise ValueError("effective_channel must end with [stream, TX_ant].")
    if eff.shape[-2] > eff.shape[-1]:
        raise ValueError("Number of streams cannot exceed the number of TX antennas.")
    alpha_t = torch.as_tensor(alpha, dtype=eff.real.dtype, device=eff.device)
    if alpha < 0:                                  # alpha is a host float here: exact host check
        raise ValueError("RZF alpha cannot be negative.")
    flags.append((torch.isfinite(eff.real).all() & torch.isfinite(eff.imag).all(), "effective_channel contains non-finite values."))
    return rzf_precoding_matrix(eff, alpha=alpha_t, precision="single")


def _sinr_nosync(layer_h, W, p, n, flags):
    """evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc(..., inter_cell_covariance=None).sinr_linear, same op sequence."""
    L, rx, tx = layer_h.shape[-3:]
    if tuple(W.shape) != (tx, L) or not torch.is_complex(layer_h) or not torch.is_complex(W):
        raise ValueError("precoding_matrix must have shape [TX_ant, layer].")
    precoded = torch.matmul(layer_h, W)
    desired = torch.diagonal(precoded, dim1=-3, dim2=-1).movedim(-1, -2)
    dnorm = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
    flags.append((~(dnorm <= 0).any(), "A desired post-precoder channel has zero norm."))
    mrc = desired / dnorm
    combined = torch.einsum("...lr,...lrj->...lj", mrc.conj(), precoded)
    total_tx = torch.as_tensor(p, dtype=layer_h.real.dtype, device=layer_h.device)
    if not p > 0:
        raise ValueError("total_tx_power_w must be positive.")
    shape = layer_h.shape[:-3] + (L,)
    stream_power = torch.broadcast_to(total_tx / float(L), shape)
    cp = torch.abs(combined) ** 2
    cp = cp * stream_power.unsqueeze(-2)
    desired_p = torch.diagonal(cp, dim1=-2, dim2=-1)
    intra = cp.sum(dim=-1) - desired_p
    noise = torch.as_tensor(n, dtype=layer_h.real.dtype, device=layer_h.device)
    if n < 0:
        raise ValueError("noise_power_w cannot be negative.")
    noise = torch.broadcast_to(noise, shape)
    den = intra + torch.zeros_like(desired_p) + noise
    flags.append((~(den <= 0).any(), "SINR denominator must be positive."))
    return desired_p / den
_VALID = {}


def site_report(report_cpu, site_ues: slice, device, *, pinned_cache: dict | None = None):
    """Slice the site's own UE rows (axis 1) and copy them host->device (pinned, non_blocking)."""
    out = {}
    for f in _UE_FIELDS:
        x = getattr(report_cpu, f)
        rows = x[:, site_ues]
        if pinned_cache is not None:
            buf = pinned_cache.get(f)
            if buf is None or buf.shape != rows.shape or buf.dtype != rows.dtype:
                buf = pinned_cache[f] = torch.empty(rows.shape, dtype=rows.dtype, pin_memory=True)
            buf.copy_(rows)
            rows = buf
        out[f] = rows.to(device, non_blocking=True)
    return replace(report_cpu, **out)


def _ver(x):
    try:
        return x._version
    except RuntimeError:                       # inference tensors: cannot be modified outside inference mode
        return 'inference'


def _validate_report_once(snap, eff):
    # The cache holds STRONG references to the validated tensors, so their id/data_ptr cannot be reused by another tensor
    # while the entry exists; the version counter catches in-place modification of normal tensors.
    key = (id(snap), _ver(snap), snap.data_ptr(), id(eff), _ver(eff), eff.data_ptr())
    hit = _VALID.get(key)
    if hit is not None and hit[0] is snap and hit[1] is eff:
        STATS['report_cache_hits'] += 1
        return
    if snap.ndim != 5 or eff.ndim != 5:
        raise ValueError("Published CSI has wrong tensor ranks")
    if snap.shape[:3] != eff.shape[:3] or snap.shape[2] != 18:
        raise ValueError("Published CSI fields disagree in batch/UE/RBG dimensions")
    if eff.shape[3] != 2 or snap.shape[-1] != eff.shape[-1]:
        raise ValueError("Published CSI needs two effective layer directions and matching TX antennas")
    if eff.device != snap.device:
        raise ValueError("Published CSI and candidates must reside on same device")
    if not torch.is_complex(snap) or not torch.is_complex(eff) or not bool(torch.isfinite(snap).all()) or not bool(torch.isfinite(eff).all()):
        raise ValueError("Published CSI must be finite complex tensors")
    STATS['report_validations'] += 1
    if len(_VALID) >= 2:
        _VALID.clear()
    _VALID[key] = (snap, eff)


def freeze_fast(
    *, allocation, candidate_ues, reported_csi, report_tti, decision_tti, subcarriers_per_rbg, serving_cell_index,
    tx_power_w, noise_power_w, reported_interference_w=0.0, batch_index=0, tti_duration_s=0.0005, missing_edges=frozenset(),
    rbg_subcarrier_spans=None,
):
    STATS['calls'] += 1
    if type(report_tti) is not int or type(decision_tti) is not int or not 0 <= report_tti <= decision_tti:
        raise ValueError("CSI report must exist and be no later than decision TTI")
    if type(tti_duration_s) is not float or not isfinite(tti_duration_s) or abs(tti_duration_s - 0.0005) > 1e-12:
        raise ValueError("Phase IV initial physical clock is exactly 0.0005 s per TTI")
    if type(subcarriers_per_rbg) is not int or subcarriers_per_rbg < 1:
        raise ValueError("subcarriers_per_rbg must be a positive integer")
    if type(serving_cell_index) is not int or serving_cell_index < 0:
        raise ValueError("invalid serving cell")
    if not isinstance(candidate_ues, torch.Tensor) or candidate_ues.ndim != 1 or candidate_ues.dtype != torch.long:
        raise TypeError("candidate_ues must be a 1D torch.long tensor")
    if type(batch_index) is not int or batch_index < 0:
        raise ValueError("invalid batch_index")
    p = _finite_positive(tx_power_w, "tx_power_w")
    n = _finite_positive(noise_power_w, "noise_power_w")
    i_floor = _finite_positive(reported_interference_w, "reported_interference_w", allow_zero=True)
    if not isinstance(allocation, CellAllocation):
        raise TypeError("allocation must be CellAllocation")
    validate_cell_allocation(allocation=allocation, num_candidates=int(candidate_ues.numel()))
    if allocation.num_user_slots > 8:
        raise ValueError("Phase IV permits at most eight UEs per RBG")
    if allocation.num_rbgs != 18:
        raise ValueError("Phase IV supports exactly 18 RBG action branches")
    spans = resolve_sc_spans(18, subcarriers_per_rbg, rbg_subcarrier_spans)
    if rbg_subcarrier_spans is not None and getattr(reported_csi, 'rbg_subcarrier_spans', None) != spans:
        raise ValueError('Published CSI report RBG frequency geometry disagrees with requested transmit plan')
    snap, eff, rank = reported_csi.csi_snapshot, reported_csi.effective_channels, reported_csi.recommended_rank
    if any(not isinstance(x, torch.Tensor) for x in (snap, eff, rank)):
        raise TypeError("Published CSI lacks snapshot/effective channels/rank")
    if rank.ndim != 2:
        raise ValueError("Published CSI has wrong tensor ranks")
    _validate_report_once(snap, eff)                                   # invariant per published report
    if snap.shape[:2] != rank.shape:
        raise ValueError("Published CSI fields disagree in batch/UE/RBG dimensions")
    if candidate_ues.device != snap.device or rank.device != snap.device:
        raise ValueError("Published CSI and candidates must reside on same device")
    # ---- one host round trip for every changing small input
    host = torch.cat([allocation.candidate_by_user_slot.reshape(-1).to(torch.long), candidate_ues,
                      rank[batch_index].to(torch.long) if rank.is_floating_point() is False else rank[batch_index].round().to(torch.long)]).cpu()
    if rank.is_floating_point() and not bool(torch.isfinite(rank).all()):
        raise ValueError("Invalid reported rank")
    S, M = allocation.candidate_by_user_slot.shape
    alloc = host[:S * M].view(S, M).tolist(); C = candidate_ues.numel()
    cand = host[S * M:S * M + C].tolist(); rank_row = host[S * M + C:].tolist()
    if batch_index >= snap.shape[0] or (C and (min(cand) < 0 or max(cand) >= snap.shape[1])):
        raise ValueError("candidate_ues do not match published CSI identity space")
    if len(set(cand)) != C:
        raise ValueError("duplicate candidate UE identity")
    bands, flags = [], []
    num_rx, num_tx = snap.shape[-2:]
    dev = snap.device
    for r in range(M):
        pos = [alloc[s][r] for s in range(S) if alloc[s][r] != -1]
        if not pos:
            continue
        phys = [cand[q] for q in pos]
        rk = [int(rank_row[u]) for u in phys]
        if any(x < 1 or x > 2 for x in rk):
            raise ValueError("invalid selected CSI rank")
        if sum(rk) > 16:
            raise ValueError("at most 16 spatial streams per RBG")
        ue_l = [i for i, x in enumerate(rk) for _ in range(x)]
        loc_l = [j for x in rk for j in range(x)]
        idx = torch.tensor([*phys, *ue_l, *loc_l], dtype=torch.long).to(dev, non_blocking=True)
        physical = idx[:len(phys)]; ue_layer = idx[len(phys):len(phys) + len(ue_l)]; local_layer = idx[len(phys) + len(ue_l):]
        layer_eff = eff[batch_index, physical, r][ue_layer, local_layer]
        miss_host = [(g, r) in missing_edges for g in phys]
        any_missing = any(miss_host)
        public_beams = None
        if any_missing:
            missing = torch.tensor(miss_host, dtype=torch.bool, device=dev)
            antenna = torch.arange(num_tx, device=dev)
            slots = (2 * physical[ue_layer] + local_layer) % num_tx
            phases = 2 * torch.pi * slots[:, None] * antenna[None, :] / num_tx
            public_beams = torch.polar(torch.ones_like(phases), phases).to(snap.dtype) / num_tx**.5
            layer_eff = torch.where(missing[ue_layer, None], public_beams.conj() * ((n + i_floor) / p)**.5, layer_eff)
        alpha = float(len(ue_l)) * (n + i_floor) / p
        W = _rzf_nosync(layer_eff, alpha, flags) if NOSYNC else _rzf(layer_eff, alpha)
        if public_beams is not None:
            W = torch.where(missing[ue_layer][None, :], public_beams.T, W)
        if W.shape != (num_tx, len(ue_l)):
            raise RuntimeError("Invalid Sionna RZF transmit matrix")
        flags.append((torch.isfinite(W).all(), "Invalid Sionna RZF transmit matrix"))
        reported_snap = snap[batch_index, physical, r]
        if any_missing:
            reported_snap = torch.where(missing[:, None, None], torch.zeros_like(reported_snap), reported_snap)
        sc_start, sc_stop = spans[r]
        band_width = sc_stop - sc_start
        if public_beams is not None:
            reported_snap = reported_snap.clone()
            for layer in [i for i, u in enumerate(ue_l) if miss_host[u]]:
                reported_snap[ue_l[layer], loc_l[layer]] = public_beams[layer].conj()
        predicted_layer_h = reported_snap[ue_layer][None, None, :, :, :].expand(1, band_width, -1, -1, -1)
        estimated_cov = None
        if i_floor:
            eye = torch.eye(num_rx, dtype=snap.dtype, device=dev)
            estimated_cov = (i_floor * eye)[None, None, None].expand(1, band_width, len(ue_l), -1, -1)
        predicted_sinr = (_sinr_nosync(predicted_layer_h, W, p, n, flags) if (NOSYNC and estimated_cov is None)
                          else _receive_sinr(predicted_layer_h, W, p, n, estimated_cov))
        if public_beams is not None:
            predicted_sinr[..., missing[ue_layer]] = 0
        if predicted_sinr.shape != (1, band_width, len(ue_l)):
            raise RuntimeError("Invalid predicted post-RZF SINR")
        flags.append((torch.isfinite(predicted_sinr).all() & ~(predicted_sinr < 0).any(), "Invalid predicted post-RZF SINR"))
        bands.append(FrozenRBG(rbg_index=r, candidate_positions=tuple(pos), physical_ues=tuple(phys), layer_ue_position=ue_layer.clone(),
                               precoder=W.detach().clone(), predicted_sinr=predicted_sinr.detach().clone(), alpha=alpha))
    if flags:
        ok = torch.stack([f for f, _ in flags]).cpu().tolist()       # one synchronisation for all data-dependent checks
        for good, (_, msg) in zip(ok, flags):
            if not good:
                raise (RuntimeError if msg.startswith('Invalid') else ValueError)(msg)
    return FrozenTransmitPlan(
        report_tti=report_tti, decision_tti=decision_tti, candidate_ues=tuple(cand), num_rbgs=18,
        subcarriers_per_rbg=subcarriers_per_rbg, serving_cell_index=serving_cell_index, batch_index=batch_index,
        tx_power_w=p, noise_power_w=n, reported_interference_w=i_floor, num_rx_ant=num_rx, num_tx_ant=num_tx, bands=tuple(bands),
        rbg_subcarrier_spans=rbg_subcarrier_spans,
        conservative_candidates=tuple(i for i, g in enumerate(cand) if any(u == g for u, _ in missing_edges)))


def plan_equal(a, b):
    """Bitwise comparison of every consumer-visible grant field. Returns (equal, max_abs_diff, first_difference)."""
    if type(a) is not type(b):
        return False, None, f'type {type(a).__name__} vs {type(b).__name__}'
    if not isinstance(a, FrozenTransmitPlan):
        return (a == b), 0., None                                     # SilentCell
    for f in ('report_tti', 'decision_tti', 'candidate_ues', 'num_rbgs', 'subcarriers_per_rbg', 'serving_cell_index', 'batch_index',
              'tx_power_w', 'noise_power_w', 'reported_interference_w', 'num_rx_ant', 'num_tx_ant', 'rbg_subcarrier_spans', 'conservative_candidates'):
        if getattr(a, f) != getattr(b, f):
            return False, None, f
    if len(a.bands) != len(b.bands):
        return False, None, 'band count'
    worst = 0.
    for x, y in zip(a.bands, b.bands):
        for f in ('rbg_index', 'candidate_positions', 'physical_ues', 'alpha'):
            if getattr(x, f) != getattr(y, f):
                return False, None, f'band {x.rbg_index} {f}'
        for f in ('layer_ue_position', 'precoder', 'predicted_sinr'):
            u, v = getattr(x, f), getattr(y, f)
            if u.shape != v.shape or u.dtype != v.dtype:
                return False, None, f'band {x.rbg_index} {f} shape/dtype'
            if not torch.equal(u, v):
                d = float((u.to(torch.complex128) - v.to(torch.complex128)).abs().max()) if u.is_floating_point() or u.is_complex() else None
                worst = max(worst, d or 0.)
                return False, d, f'band {x.rbg_index} {f}'
    return True, 0., None
