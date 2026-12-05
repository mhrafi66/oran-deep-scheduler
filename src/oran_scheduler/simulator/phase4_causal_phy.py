"""Phase IV, Round 2: report-only transmit planning and actual-channel decoding.

This is an OPT-IN, reduced-band, one-cell physical adapter. It deliberately does
not modify the legacy Nokia evaluator. The transmitter design requires only the
published ideal-SVD CSI surrogate from the existing Task-7 reporting adapter.
The actual channel can enter only :func:`decode_frozen_plan`, after the transmit
precoders and predicted SINRs are frozen.

The initial disturbance predictor is a *declared report-only scalar floor*, not
oracle current interference. The receiver's current inter-cell covariance is
still the legacy always-on/isotropic model; scheduled neighbors are Round 4.
Frequency-flat reported snapshots are expanded within each RBG for estimated
SINR; this is a declared link-abstraction approximation, not perfect CSI.
No PHY/BLER calibration or deployment latency guarantee is implied.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Mapping

import torch

from oran_scheduler.schedulers.allocation import (
    CellAllocation, selected_candidates_for_rbg, validate_cell_allocation,
)
from oran_scheduler.simulator.service_aware_nr_grants import WholeGrantLink


@dataclass(frozen=True)
class FrozenRBG:
    rbg_index: int
    candidate_positions: tuple[int, ...]
    physical_ues: tuple[int, ...]
    layer_ue_position: torch.Tensor
    precoder: torch.Tensor  # TX antenna x physical layer, already frozen
    predicted_sinr: torch.Tensor  # [1, subcarriers, physical layer]
    alpha: float


@dataclass(frozen=True)
class FrozenTransmitPlan:
    report_tti: int
    decision_tti: int
    candidate_ues: tuple[int, ...]
    num_rbgs: int
    subcarriers_per_rbg: int
    serving_cell_index: int
    batch_index: int
    tx_power_w: float
    noise_power_w: float
    reported_interference_w: float
    num_rx_ant: int
    num_tx_ant: int
    bands: tuple[FrozenRBG, ...]
    # None denotes the validated uniform reduced-band path. When supplied,
    # these are the exact contiguous SC spans corresponding to each NR RBG.
    rbg_subcarrier_spans: tuple[tuple[int, int], ...] | None = None
    conservative_candidates: tuple[int, ...] = ()


@dataclass(frozen=True)
class ActualGrantSINR:
    """Actual post-precoder SINR, indexed in the SAME order as plan.bands."""
    band_sinrs: tuple[torch.Tensor, ...]  # [symbol, subcarrier, layer]


def _finite_positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TypeError(f"{name} must be a finite scalar")
    out = float(value)
    if not isfinite(out) or (out < 0 if allow_zero else out <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return out


def _rzf(effective: torch.Tensor, alpha: float) -> torch.Tensor:
    # Same Sionna RZF routine as the already implemented Nokia evaluator.
    from oran_scheduler.phy.mu_mimo import compute_rzf_matrix
    return compute_rzf_matrix(effective_channel=effective, alpha=alpha)


def _receive_sinr(
    layer_h: torch.Tensor, precoder: torch.Tensor, power: float,
    noise: float, covariance: torch.Tensor | None,
) -> torch.Tensor:
    from oran_scheduler.phy.mu_mimo import evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc
    data = evaluate_mu_mimo_layer_sinr_with_post_precoder_mrc(
        layer_physical_channel=layer_h,
        precoding_matrix=precoder,
        total_tx_power_w=power,
        noise_power_w=noise,
        inter_cell_covariance=covariance,
    )
    return data.sinr_linear


def _actual_interference_cov(
    all_bs_channel: torch.Tensor, serving_cell: int, power: float,
) -> torch.Tensor:
    from oran_scheduler.phy.mu_mimo_rbg import compute_isotropic_inter_cell_covariance
    return compute_isotropic_inter_cell_covariance(
        all_bs_channel=all_bs_channel,
        serving_cell_index=serving_cell,
        tx_power_per_subcarrier_w=power,
    )


@torch.no_grad()
def freeze_transmitter_from_report(
    *, allocation: CellAllocation, candidate_ues: torch.Tensor,
    reported_csi: Any, report_tti: int, decision_tti: int,
    subcarriers_per_rbg: int, serving_cell_index: int,
    tx_power_w: float, noise_power_w: float,
    reported_interference_w: float | torch.Tensor = 0.0, batch_index: int = 0,
    tti_duration_s: float = 0.0005, missing_edges=frozenset(),
    rbg_subcarrier_spans: tuple[tuple[int, int], ...] | None = None,
) -> FrozenTransmitPlan:
    """Create a transmit plan with NO argument for actual/hidden channel.

    reported_csi is the published `IdealSVDCSIData`, not raw live channel H.
    candidate_ues are physical indices in both the CSI and subsequent H arrays
    (handover/index remapping requires a new contract in Round 3).

    reported_interference_w is either one scalar floor (legacy; 0 means the
    predicted SINR ignores inter-cell interference) or a [physical UE, RBG]
    tensor of interference the UEs measured at their CSI occasion, in W per
    subcarrier and receive antenna. The tensor form is a published report
    quantity, never the current channel.
    """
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
    measured_i = None
    if isinstance(reported_interference_w, torch.Tensor):
        measured_i = reported_interference_w
        if (measured_i.ndim != 2 or measured_i.shape[1] != 18 or torch.is_complex(measured_i)
                or not bool(torch.isfinite(measured_i).all()) or bool((measured_i < 0).any())):
            raise ValueError("measured interference must be a finite nonnegative [UE, 18] tensor")
        i_floor = 0.0
    else:
        i_floor = _finite_positive(reported_interference_w, "reported_interference_w", allow_zero=True)
    if not isinstance(allocation, CellAllocation):
        raise TypeError("allocation must be CellAllocation")
    validate_cell_allocation(allocation=allocation, num_candidates=int(candidate_ues.numel()))
    if allocation.num_user_slots > 8:
        raise ValueError("Phase IV permits at most eight UEs per RBG")
    if allocation.num_rbgs != 18:
        raise ValueError("Phase IV supports exactly 18 RBG action branches")
    from oran_scheduler.simulator.phase4_frequency_geometry import resolve_sc_spans
    spans = resolve_sc_spans(18, subcarriers_per_rbg, rbg_subcarrier_spans)
    if rbg_subcarrier_spans is not None and (
        getattr(reported_csi, 'rbg_subcarrier_spans', None) != spans
    ):
        raise ValueError('Published CSI report RBG frequency geometry disagrees with requested transmit plan')
    snap = reported_csi.csi_snapshot
    eff = reported_csi.effective_channels
    rank = reported_csi.recommended_rank
    if any(not isinstance(x, torch.Tensor) for x in (snap, eff, rank)):
        raise TypeError("Published CSI lacks snapshot/effective channels/rank")
    if snap.ndim != 5 or eff.ndim != 5 or rank.ndim != 2:
        raise ValueError("Published CSI has wrong tensor ranks")
    if snap.shape[:3] != eff.shape[:3] or snap.shape[:2] != rank.shape or snap.shape[2] != 18:
        raise ValueError("Published CSI fields disagree in batch/UE/RBG dimensions")
    if eff.shape[3] != 2 or snap.shape[-1] != eff.shape[-1]:
        raise ValueError("Published CSI needs two effective layer directions and matching TX antennas")
    if batch_index >= snap.shape[0] or (candidate_ues.numel() and
        (bool((candidate_ues < 0).any()) or bool((candidate_ues >= snap.shape[1]).any()))):
        raise ValueError("candidate_ues do not match published CSI identity space")
    if measured_i is not None and (measured_i.shape[0] != snap.shape[1] or measured_i.device != snap.device):
        raise ValueError("measured interference must cover the CSI UE identity space on the same device")
    if candidate_ues.device != snap.device or eff.device != snap.device or rank.device != snap.device:
        raise ValueError("Published CSI and candidates must reside on same device")
    if candidate_ues.unique().numel() != candidate_ues.numel():
        raise ValueError("duplicate candidate UE identity")
    if not torch.is_complex(snap) or not torch.is_complex(eff) or not bool(torch.isfinite(snap).all()) or not bool(torch.isfinite(eff).all()):
        raise ValueError("Published CSI must be finite complex tensors")
    if not bool(torch.isfinite(rank).all()):
        raise ValueError("Invalid reported rank")

    bands: list[FrozenRBG] = []
    num_rx, num_tx = snap.shape[-2:]
    for r in range(allocation.num_rbgs):
        selected_pos = selected_candidates_for_rbg(allocation=allocation, rbg_index=r)
        if selected_pos.numel() == 0:
            continue
        physical = candidate_ues[selected_pos]
        selected_rank = rank[batch_index, physical].to(dtype=torch.long)
        if bool(((selected_rank < 1) | (selected_rank > 2)).any()):
            raise ValueError("invalid selected CSI rank")
        if int(selected_rank.sum().item()) > 16:
            raise ValueError("at most 16 spatial streams per RBG")
        selected_layer = torch.nonzero(
            torch.arange(2, device=snap.device)[None, :] < selected_rank[:, None],
            as_tuple=False,
        )
        ue_layer = selected_layer[:, 0]
        local_layer = selected_layer[:, 1]
        layer_eff = eff[batch_index, physical, r][ue_layer, local_layer]
        missing = torch.tensor([(int(g), r) in missing_edges for g in physical.tolist()],
                               dtype=torch.bool, device=snap.device)
        if measured_i is None:
            layer_i = None
            disturbance = n + i_floor
        else:
            layer_i = measured_i[physical[ue_layer], r].to(snap.real.dtype)
            disturbance = n + float(layer_i.mean())
        public_beams = None
        if bool(missing.any()):
            # Predeclared orthonormal DFT columns, independent of hidden or stale
            # entries. Retries preserve their original rank, including rank two.
            antenna = torch.arange(num_tx, device=snap.device)
            slots = (2 * physical[ue_layer] + local_layer) % num_tx
            phases = 2 * torch.pi * slots[:, None] * antenna[None, :] / num_tx
            public_beams = torch.polar(torch.ones_like(phases), phases).to(snap.dtype) / num_tx**.5
            layer_eff = torch.where(missing[ue_layer, None], public_beams.conj() * (disturbance/p)**.5, layer_eff)
        alpha = float(len(ue_layer)) * disturbance / p
        W = _rzf(layer_eff, alpha)
        if public_beams is not None:
            W = torch.where(missing[ue_layer][None, :], public_beams.T, W)
        if W.shape != (num_tx, len(ue_layer)) or not bool(torch.isfinite(W).all()):
            raise RuntimeError("Invalid Sionna RZF transmit matrix")
        reported_snap = snap[batch_index, physical, r]
        reported_snap = torch.where(missing[:, None, None], torch.zeros_like(reported_snap), reported_snap)
        sc_start, sc_stop = spans[r]
        band_width = sc_stop - sc_start
        if public_beams is not None:
            reported_snap = reported_snap.clone()
            for layer in torch.where(missing[ue_layer])[0].tolist():
                reported_snap[ue_layer[layer], local_layer[layer]] = public_beams[layer].conj()
        predicted_layer_h = reported_snap[ue_layer][None, None, :, :, :].expand(
            1, band_width, -1, -1, -1,
        )
        estimated_cov = None
        if layer_i is not None:
            eye = torch.eye(num_rx, dtype=snap.dtype, device=snap.device)
            estimated_cov = (layer_i[:, None, None] * eye)[None, None].expand(
                1, band_width, -1, -1, -1,
            )
        elif i_floor:
            eye = torch.eye(num_rx, dtype=snap.dtype, device=snap.device)
            estimated_cov = (i_floor * eye)[None, None, None].expand(
                1, band_width, len(ue_layer), -1, -1,
            )
        predicted_sinr = _receive_sinr(predicted_layer_h, W, p, n, estimated_cov)
        if public_beams is not None:
            predicted_sinr[..., missing[ue_layer]] = 0
        if predicted_sinr.shape != (1, band_width, len(ue_layer)) or not bool(torch.isfinite(predicted_sinr).all()) or bool((predicted_sinr < 0).any()):
            raise RuntimeError("Invalid predicted post-RZF SINR")
        bands.append(FrozenRBG(
            rbg_index=r,
            candidate_positions=tuple(int(v) for v in selected_pos.tolist()),
            physical_ues=tuple(int(v) for v in physical.tolist()),
            layer_ue_position=ue_layer.clone(),
            precoder=W.detach().clone(),
            predicted_sinr=predicted_sinr.detach().clone(),
            alpha=alpha,
        ))
    return FrozenTransmitPlan(
        report_tti=report_tti, decision_tti=decision_tti,
        candidate_ues=tuple(int(v) for v in candidate_ues.tolist()),
        num_rbgs=18, subcarriers_per_rbg=subcarriers_per_rbg,
        serving_cell_index=serving_cell_index, batch_index=batch_index,
        tx_power_w=p, noise_power_w=n,
        reported_interference_w=i_floor if measured_i is None else float(measured_i.mean()),
        num_rx_ant=num_rx, num_tx_ant=num_tx, bands=tuple(bands),
        rbg_subcarrier_spans=rbg_subcarrier_spans,
        conservative_candidates=tuple(i for i,g in enumerate(candidate_ues.tolist()) if any(u == g for u,_ in missing_edges)),
    )


@torch.no_grad()
def decode_frozen_plan(
    plan: FrozenTransmitPlan, *, current_h_freq: torch.Tensor,
    physical_tti: int,
) -> ActualGrantSINR:
    """Only here may hidden actual H affect post-precoder reception/BLER."""
    if type(physical_tti) is not int or physical_tti != plan.decision_tti:
        raise ValueError("Physical TTI does not match frozen plan TTI")
    h = current_h_freq
    if not isinstance(h, torch.Tensor) or h.ndim != 7 or not torch.is_complex(h):
        raise ValueError("current_h_freq must be complex [batch, UE, RX, BS, TX, symbol, SC]")
    from oran_scheduler.simulator.phase4_frequency_geometry import plan_sc_spans
    spans = plan_sc_spans(plan)
    if (h.shape[-1] != spans[-1][1]
        or h.shape[2] != plan.num_rx_ant or h.shape[4] != plan.num_tx_ant
        or plan.serving_cell_index >= h.shape[3] or plan.batch_index >= h.shape[0]
        or h.shape[-2] not in (1, 14)):
        raise ValueError("Current channel geometry does not match the frozen plan")
    if plan.candidate_ues and max(plan.candidate_ues) >= h.shape[1]:
        raise ValueError("Current channel UE dimensions do not match report")
    if plan.bands and h.device != plan.bands[0].precoder.device:
        raise ValueError("CSI precoder and physical channel must be on the same device")
    if not bool(torch.isfinite(h).all()):
        raise ValueError("Nonfinite true physical channel")
    true_sinrs: list[torch.Tensor] = []
    for band in plan.bands:
        start, stop = spans[band.rbg_index]
        # [selected UE, symbol, SC, BS, RX, TX]
        all_bs = h[
            plan.batch_index, list(band.physical_ues), :, :, :, :, start:stop
        ].permute(0, 4, 5, 2, 1, 3).contiguous()
        actual_serving = all_bs[:, :, :, plan.serving_cell_index, :, :]
        layer_h = actual_serving[band.layer_ue_position].permute(1, 2, 0, 3, 4).contiguous()
        # The actual interference is used only for reception. This reproduces
        # the old isotropic-neighbor diagnostic, NOT scheduled-cell coupling.
        covariance = _actual_interference_cov(all_bs, plan.serving_cell_index, plan.tx_power_w)
        layer_cov = covariance[band.layer_ue_position].permute(1, 2, 0, 3, 4).contiguous()
        sinr = _receive_sinr(layer_h, band.precoder, plan.tx_power_w, plan.noise_power_w, layer_cov)
        if sinr.shape != (h.shape[-2], stop-start, len(band.layer_ue_position)):
            raise RuntimeError("Unexpected actual SINR shape")
        if not bool(torch.isfinite(sinr).all()) or bool((sinr < 0).any()):
            raise RuntimeError("Invalid actual SINR")
        true_sinrs.append(sinr)
    return ActualGrantSINR(tuple(true_sinrs))


def _per_ue_sinr(
    plan: FrozenTransmitPlan, outcome: ActualGrantSINR,
    *, num_slot_ofdm_symbols: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]]:
    if len(outcome.band_sinrs) != len(plan.bands):
        raise ValueError("Mismatch in predicted/actual band count")
    pending: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
    for band, current in zip(plan.bands, outcome.band_sinrs):
        for ue_pos, candidate in enumerate(band.candidate_positions):
            idx = torch.nonzero(band.layer_ue_position == ue_pos).flatten()
            pred = band.predicted_sinr.index_select(-1, idx)
            actual = current.index_select(-1, idx)
            if pred.shape[0] not in (1, num_slot_ofdm_symbols) or actual.shape[0] not in (1, num_slot_ofdm_symbols):
                raise ValueError("Unexpected number of physical/estimated OFDM symbols")
            pred = pred.expand(num_slot_ofdm_symbols, -1, -1)
            actual = actual.expand(num_slot_ofdm_symbols, -1, -1)
            pending.setdefault(candidate, []).append((band.rbg_index, pred, actual))
    result: dict[int, tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]] = {}
    for candidate, rows in pending.items():
        rows.sort(key=lambda row: row[0])
        p = torch.cat([x[1] for x in rows], dim=1)
        a = torch.cat([x[2] for x in rows], dim=1)
        if p.shape != a.shape:
            raise ValueError("Predicted/actual TB dimensions disagree")
        result[candidate] = (p, a, tuple(x[0] for x in rows))
    return result


def _validate_phy_tbler(tbler: torch.Tensor, bler: torch.Tensor | None) -> torch.Tensor:
    """Convert ONLY Sionna's documented missing-BLER-table sentinel to NACK.

    Sionna 2.0.1 fills missing BLER rows with +inf, then computes
    ``1 - (1 - BLER)**num_cb``. The result can be +inf *or* -inf depending
    on the parity of ``num_cb``. Neither value is a legitimate probability.
    This bridge conservatively assigns TBLER=1 for an *identified missing
    BLER row*. It still raises on NaN, negative BLER, invalid finite
    probabilities, or nonfinite TBLER without a matching +inf BLER sentinel.
    """
    import warnings
    if not isinstance(tbler, torch.Tensor):
        raise TypeError('Sionna TBLER must be a tensor')
    if bler is not None:
        if not isinstance(bler, torch.Tensor) or bler.shape != tbler.shape:
            raise ValueError('Sionna BLER and TBLER shape mismatch')
        missing = torch.isposinf(bler)
        if bool((missing & ~torch.isinf(tbler)).any()):
            raise RuntimeError('Missing BLER row did not yield infinite TBLER')
        if bool((~missing & (~torch.isfinite(bler) | (bler < 0) | (bler > 1))).any()):
            raise RuntimeError('Invalid Sionna BLER (not a documented missing row)')
        if bool(missing.any()):
            warnings.warn(
                'Sionna BLER table has no row for a scheduled MCS; '
                'treating this transport block as a deterministic NACK. '
                'Investigate missing table coverage before research-scale training.',
                RuntimeWarning, stacklevel=2,
            )
            tbler = torch.where(missing, torch.ones_like(tbler), tbler)
    if not bool(torch.isfinite(tbler).all()) or bool(((tbler < 0) | (tbler > 1)).any()):
        raise RuntimeError('Sionna PHY produced an invalid TBLER without a valid missing-row sentinel')
    return tbler


@torch.no_grad()
def finalize_causal_whole_grant_links(
    *, plan: FrozenTransmitPlan, outcome: ActualGrantSINR,
    config: Any,
    link_blocks_factory: Callable[[Any], tuple[Any, Any]] | None = None,
    forced_mcs_by_candidate: Mapping[int, int] | None = None,
    grant_data_re_per_prb: int | None = None,
    sinr_offset_db_by_candidate: Mapping[int, float] | None = None,
    prior_actual_sinr_by_candidate: Mapping[int, torch.Tensor] | None = None,
    actual_sinr_out: dict | None = None,
) -> dict[int, WholeGrantLink]:
    """Run ILLA on *predicted* SINR and PHYAbstraction on *actual* SINR.

    sinr_offset_db_by_candidate holds OLLA offsets (dB, subtracted from the
    predicted SINR before MCS selection). It never touches the actual SINR.

    HARQ Chase combining: ``prior_actual_sinr_by_candidate`` maps a
    retransmitting candidate to the summed actual SINR of its earlier attempts
    (same RE grid); it is added to this attempt's SINR before the BLER lookup.
    If ``actual_sinr_out`` is a dict it receives every candidate's (combined)
    actual SINR, for the next attempt.

    Test-only factory injection allows deterministic CPU contract testing; the
    production default uses the repository's Sionna LA blocks unchanged.
    """
    candidate_data = _per_ue_sinr(plan, outcome, num_slot_ofdm_symbols=config.num_slot_ofdm_symbols)
    if grant_data_re_per_prb is not None:
        # Explicit stationary, normal-slot grant. A varying symbol grid needs
        # the actual DMRS/data-RE mask, not this representative-symbol slice.
        if (grant_data_re_per_prb not in (132, 144, 156) or config.num_slot_ofdm_symbols != 14
                or any(b.shape[0] != 1 for b in outcome.band_sinrs)
                or any(p.shape[1] % 12 for p, _, _ in candidate_data.values())):
            raise ValueError('Expected stationary 14-symbol grid with 132, 144 or 156 data RE/PRB')
        data_symbols = grant_data_re_per_prb // 12
        candidate_data = {u: (p[:data_symbols], a[:data_symbols], bands)
                          for u, (p, a, bands) in candidate_data.items()}
    # PDSCH Table 2 in Sionna 2.0.1 has no calibrated rows for MCS 0/1.
    # MCS 2 is the smallest *calibrated* coding choice. Never manufacture
    # BLER values for unsupported MCS 0 during a missing-report grant.
    forced = dict.fromkeys(plan.conservative_candidates, 2)
    forced.update(forced_mcs_by_candidate or {})
    if any(type(k) is not int or k not in candidate_data or type(v) is not int
           or not 0 <= v <= 27 for k, v in forced.items()):
        raise ValueError('Forced HARQ MCS must map scheduled candidate to NR table-2 MCS 0..27')
    if not candidate_data:
        return {}
    if prior_actual_sinr_by_candidate:
        for u, prior in prior_actual_sinr_by_candidate.items():
            if u in candidate_data:
                pred, act, rbgs = candidate_data[u]
                if prior.shape != act.shape:
                    raise ValueError('HARQ combining needs the same RE grid on every attempt')
                candidate_data[u] = (pred, act + prior, rbgs)
    if actual_sinr_out is not None:
        actual_sinr_out.update({u: act for u, (_p, act, _r) in candidate_data.items()})
    if sinr_offset_db_by_candidate:
        from math import isfinite as _isfinite
        scaled = {}
        for u, (pred, act, rbgs) in candidate_data.items():
            off = float(sinr_offset_db_by_candidate.get(u, 0.0))
            if not _isfinite(off):
                raise ValueError('OLLA offset must be finite')
            scaled[u] = (pred * 10 ** (-off / 10) if off else pred, act, rbgs)
        candidate_data = scaled
    if link_blocks_factory is None:
        from oran_scheduler.phy.link_adaptation import create_link_adaptation_blocks
        link_blocks_factory = create_link_adaptation_blocks
    phy, illa = link_blocks_factory(config)
    grouped: dict[tuple[int, int, int], list[tuple[int, torch.Tensor, torch.Tensor, tuple[int, ...]]]] = {}
    for candidate, (pred, actual, rbgs) in candidate_data.items():
        grouped.setdefault(tuple(pred.shape), []).append((candidate, pred, actual, rbgs))
    links: dict[int, WholeGrantLink] = {}
    for items in grouped.values():
        predicted = torch.stack([x[1] for x in items], dim=2).unsqueeze(0)
        actual = torch.stack([x[2] for x in items], dim=2).unsqueeze(0)
        mcs, _ = illa(
            sinr=predicted, mcs_table_index=config.mcs_table_index,
            mcs_category=config.mcs_category, return_lowest_available_mcs=True,
        )
        # HARQ retransmissions retain the original coding/TBS configuration.
        # A reported CSI update may alter the transmit beam, but it must not
        # silently reselect the MCS of the pending coded transport block.
        if forced:
            flat = mcs.reshape(-1).clone()
            for item_index, (candidate, _pred, _actual, _rbgs) in enumerate(items):
                if candidate in forced:
                    flat[item_index] = forced[candidate]
            mcs = flat.reshape_as(mcs)
        _, _, _, tbler, bler = phy(
            mcs_index=mcs, sinr=actual, mcs_table_index=config.mcs_table_index,
            mcs_category=config.mcs_category,
        )
        tbler = _validate_phy_tbler(tbler, bler)
        mcs_cpu = mcs.reshape(-1).detach().to(device="cpu", dtype=torch.long).tolist()
        tbler_cpu = tbler.reshape(-1).detach().to(device="cpu").tolist()
        if len(mcs_cpu) != len(items) or len(tbler_cpu) != len(items):
            raise RuntimeError("ILLAs returned inconsistent candidate dimensions")
        for (candidate, _p, _a, rbgs), index, err in zip(items, mcs_cpu, tbler_cpu):
            links[candidate] = WholeGrantLink(
                candidate_index=candidate, assigned_rbgs=rbgs,
                mcs_index=int(index), tbler=float(err),
                num_layers=int(_p.shape[-1]),
            )
    return links
