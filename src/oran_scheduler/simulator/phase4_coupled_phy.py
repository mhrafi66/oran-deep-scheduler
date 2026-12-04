"""Phase V Round 4: action-dependent, synchronized inter-cell PHY.

Each gNB/cell freezes its own transmitter plan from *published* CSI using
``freeze_transmitter_from_report``. Only after ALL cells have committed their
plans may this trusted simulator read current hidden channels and compute the
cross-cell covariance from *actual scheduled beams* on each RBG.

Silence is explicit: all BS/cell indexes must be represented, by either a
FrozenTransmitPlan or SilentCell. A missing cell is never modeled by a hidden
always-on isotropic interferer. The existing perfect-CSI and isotropic paths
remain untouched for the Nokia/open-diagnostic baseline.

The validated uniform reduced-band path remains supported. The explicit
span mode additionally supports 273 PRBs with 17 full 16-PRB RBGs and one
partial final RBG.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from oran_scheduler.simulator.phase4_causal_phy import (
    FrozenTransmitPlan, ActualGrantSINR, _receive_sinr,
)


@dataclass(frozen=True)
class SilentCell:
    """Explicit no-TX choice for this physical TTI and BS index."""
    serving_cell_index: int
    decision_tti: int


@dataclass(frozen=True)
class BackgroundCell(SilentCell):
    """A sector outside the simulated area, modelled as a fully loaded interferer.

    Small runs simulate only a few cells in detail. The other sectors of the
    21-sector layout still exist physically; leaving them silent would make
    the network unrealistically quiet. A background cell schedules nobody
    and is never decoded (it *is* a SilentCell for the scheduler), but on
    every RBG it radiates ``tx_power_w`` spread evenly over its ports
    (isotropic, i.e. random beams on average), the usual full-load
    assumption for the outer tiers of a system simulation. It is declared
    explicitly, so no cell is ever an implicit hidden interferer.
    """
    tx_power_w: float = 0.0


CellTransmission = FrozenTransmitPlan | SilentCell


def _index_bands(plan: FrozenTransmitPlan) -> dict[int, object]:
    bands = {b.rbg_index: b for b in plan.bands}
    if len(bands) != len(plan.bands):
        raise ValueError('Repeated RBG in frozen transmit plan')
    if any(b < 0 or b >= plan.num_rbgs for b in bands):
        raise ValueError('Out-of-range RBG in frozen transmit plan')
    return bands


@torch.no_grad()
def scheduled_interference_covariance(
    *, all_bs_channel: torch.Tensor, serving_cell_index: int,
    rbg_index: int, transmissions: Mapping[int, CellTransmission],
) -> torch.Tensor:
    """Sum *scheduled* neighbor H W W^H H^H, with equal stream power.

    all_bs_channel: [victim_UE, OFDM_symbol, SC, BS, RX, TX].
    Output: [victim_UE, OFDM_symbol, SC, RX, RX].

    Unlike always-on isotropic covariance this is EXACTLY ZERO when all
    nonserving cells are silent on this RBG. An inactive RBG contributes zero.
    ``transmissions`` must contain every physical BS to avoid missing load.
    """
    h = all_bs_channel
    if not isinstance(h, torch.Tensor) or h.ndim != 6 or not torch.is_complex(h):
        raise TypeError('all_bs_channel must be complex [UE,symbol,SC,BS,RX,TX]')
    if not bool(torch.isfinite(h).all()):
        raise ValueError('Nonfinite physical channel')
    U, S, F, num_bs, R, T = h.shape
    if num_bs < 1 or not (0 <= serving_cell_index < num_bs):
        raise ValueError('Invalid serving cell')
    if set(transmissions) != set(range(num_bs)):
        raise ValueError('All physical cells must declare a plan or explicit silence')
    if type(rbg_index) is not int or rbg_index < 0:
        raise ValueError('Invalid RBG index')
    cov = h.new_zeros((U, S, F, R, R))
    for neighbor in range(num_bs):
        if neighbor == serving_cell_index:
            continue
        plan = transmissions[neighbor]
        if isinstance(plan, SilentCell):
            if plan.serving_cell_index != neighbor:
                raise ValueError('Silent cell index mismatch')
            if isinstance(plan, BackgroundCell) and plan.tx_power_w > 0:
                # Full load, power split evenly over the T ports: P/T * H H^H.
                hn = h[:, :, :, neighbor]
                cov = cov + (plan.tx_power_w / T) * torch.einsum('usfrt,usfqt->usfrq', hn, hn.conj())
            continue
        if not isinstance(plan, FrozenTransmitPlan) or plan.serving_cell_index != neighbor:
            raise ValueError('Missing or invalid scheduled neighbor plan')
        band = _index_bands(plan).get(rbg_index)
        if band is None:
            continue
        W = band.precoder
        if (W.ndim != 2 or W.shape[0] != T or W.shape[1] < 1
                or W.device != h.device or W.dtype != h.dtype
                or not bool(torch.isfinite(W).all())
                or not (plan.tx_power_w > 0)):
            raise ValueError('Invalid frozen neighbor beam/power')
        # [victim UE, symbol, subcarrier, RX, neighbor stream]
        hw = torch.einsum('usfrt,tl->usfrl', h[:, :, :, neighbor], W)
        cov = cov + (plan.tx_power_w / W.shape[1]) * torch.einsum(
            'usfrl,usfql->usfrq', hw, hw.conj()
        )
    return cov


@torch.no_grad()
def scheduled_interference_covariance_batched(
    *, all_bs_channel: torch.Tensor, serving_cell_index: int,
    rbg_index: int, transmissions: Mapping[int, CellTransmission],
) -> torch.Tensor:
    """Same result as :func:`scheduled_interference_covariance`, vectorized.

    All neighbours that transmit on ``rbg_index`` are stacked (beams
    zero-padded to the largest layer count) and summed in two einsums, and
    the finiteness checks run once on the stack instead of once per
    neighbour. Each check forces the CPU to wait for the GPU, so the loop
    version spends most of its time waiting. Results agree with the loop to
    float round-off (the summation order differs); the loop stays the
    reference and is used for legacy replay.
    """
    h = all_bs_channel
    if not isinstance(h, torch.Tensor) or h.ndim != 6 or not torch.is_complex(h):
        raise TypeError('all_bs_channel must be complex [UE,symbol,SC,BS,RX,TX]')
    U, S, F, num_bs, R, T = h.shape
    if num_bs < 1 or not (0 <= serving_cell_index < num_bs):
        raise ValueError('Invalid serving cell')
    if set(transmissions) != set(range(num_bs)):
        raise ValueError('All physical cells must declare a plan or explicit silence')
    if type(rbg_index) is not int or rbg_index < 0:
        raise ValueError('Invalid RBG index')
    beams, powers, background, bg_powers = [], [], [], []
    for neighbor in range(num_bs):
        if neighbor == serving_cell_index:
            continue
        plan = transmissions[neighbor]
        if isinstance(plan, SilentCell):
            if plan.serving_cell_index != neighbor:
                raise ValueError('Silent cell index mismatch')
            if isinstance(plan, BackgroundCell) and plan.tx_power_w > 0:
                background.append(neighbor)
                bg_powers.append(plan.tx_power_w / T)
            continue
        if not isinstance(plan, FrozenTransmitPlan) or plan.serving_cell_index != neighbor:
            raise ValueError('Missing or invalid scheduled neighbor plan')
        band = _index_bands(plan).get(rbg_index)
        if band is None:
            continue
        W = band.precoder
        if (W.ndim != 2 or W.shape[0] != T or W.shape[1] < 1 or W.device != h.device
                or W.dtype != h.dtype or not (plan.tx_power_w > 0)):
            raise ValueError('Invalid frozen neighbor beam/power')
        beams.append((neighbor, W))
        powers.append(plan.tx_power_w / W.shape[1])
    cov = h.new_zeros((U, S, F, R, R))
    real = h.real.dtype
    if beams:
        width = max(W.shape[1] for _, W in beams)
        stack = h.new_zeros((len(beams), T, width))
        for i, (_, W) in enumerate(beams):
            stack[i, :, :W.shape[1]] = W
        checks = [h, stack]
    else:
        checks = [h]
    if not bool(torch.stack([torch.isfinite(x).all() for x in checks]).all()):
        raise ValueError('Nonfinite physical channel or neighbor beam')
    if beams:
        index = torch.tensor([n for n, _ in beams], device=h.device)
        scale = torch.tensor(powers, device=h.device, dtype=real).sqrt()
        hw = torch.einsum('usfnrt,ntl->usfnrl', h.index_select(3, index), stack) * scale[:, None, None]
        cov = cov + torch.einsum('usfnrl,usfnql->usfrq', hw, hw.conj())
    if background:
        index = torch.tensor(background, device=h.device)
        scale = torch.tensor(bg_powers, device=h.device, dtype=real).sqrt()
        hb = h.index_select(3, index) * scale[:, None, None]
        cov = cov + torch.einsum('usfnrt,usfnqt->usfrq', hb, hb.conj())
    return cov


@torch.no_grad()
def decode_coupled_frozen_plans(
    *, transmissions: Mapping[int, CellTransmission],
    current_h_freq: torch.Tensor, physical_tti: int,
    vectorized_interference: bool = False,
) -> dict[int, ActualGrantSINR]:
    """Decode ALL cells from one shared hidden H after ALL local TX freeze.

    The return mapping is keyed by physical cell index. A cell's own serving
    signal and MRC use actual H; interfering beams are fixed, never recomputed
    from current H. This function does not adapt MCS or make actor decisions.
    """
    h = current_h_freq
    dense = isinstance(h, torch.Tensor)
    if not dense and (not callable(getattr(h, "read", None)) or h.tti != physical_tti):
        raise ValueError("Invalid or stale streamed physical channel")
    if h.ndim != 7 or (dense and (not torch.is_complex(h) or not bool(torch.isfinite(h).all()))):
        raise TypeError('current_h_freq must be finite complex [B,UE,RX,BS,TX,symbol,SC]')
    if type(physical_tti) is not int or physical_tti < 0:
        raise ValueError('Invalid physical TTI')
    B, U, RX, BS, TX, S, SC = h.shape
    if S not in (1, 14) or set(transmissions) != set(range(BS)):
        raise ValueError('Every BS must have a plan or an explicit silent cell')
    from oran_scheduler.simulator.phase4_frequency_geometry import plan_sc_spans
    plans = {}
    common_spans = None
    for bs in range(BS):
        plan = transmissions[bs]
        if not isinstance(plan, (FrozenTransmitPlan, SilentCell)):
            raise TypeError('Invalid physical cell transmission')
        if plan.serving_cell_index != bs or plan.decision_tti != physical_tti:
            raise ValueError('Mixed cell/TTI transmission plans')
        if isinstance(plan, FrozenTransmitPlan):
            spans = plan_sc_spans(plan)
            if (plan.num_rbgs != 18 or spans[-1][1] != SC
                    or plan.num_rx_ant != RX or plan.num_tx_ant != TX
                    or not (0 <= plan.batch_index < B)
                    or any(u < 0 or u >= U for u in plan.candidate_ues)
                    or len(set(plan.candidate_ues)) != len(plan.candidate_ues)):
                raise ValueError('Frozen plan channel geometry/UE mapping mismatch')
            if common_spans is not None and spans != common_spans:
                raise ValueError("Coupled cells cannot disagree about RBG frequency spans")
            common_spans = spans
            plans[bs] = plan
    # One channel snapshot and one immutable plan set; evaluation order does
    # not change physical outcomes or the receiver interference covariance.
    result: dict[int, ActualGrantSINR] = {}
    for bs in sorted(plans):
        plan = plans[bs]
        sinrs = []
        spans = plan_sc_spans(plan)
        for band in plan.bands:
            start, stop = spans[band.rbg_index]
            pieces = []
            width = stop - start if dense else h.frequency_chunk
            for left in range(start, stop, width):
                right = min(stop, left + width)
                if dense:
                    all_bs = h[plan.batch_index, list(band.physical_ues), :, :, :, :, left:right].permute(
                        0, 4, 5, 2, 1, 3).contiguous()
                else:
                    all_bs = h.read(plan.batch_index, band.physical_ues, left, right)
                    if tuple(all_bs.shape) != (len(band.physical_ues), S, right-left, BS, RX, TX):
                        raise ValueError("Streamed physical channel axes differ from declared geometry")
                layer_h = all_bs[:, :, :, bs][band.layer_ue_position].permute(
                    1, 2, 0, 3, 4
                ).contiguous()
                interference = (scheduled_interference_covariance_batched if vectorized_interference
                                else scheduled_interference_covariance)
                cov = interference(
                    all_bs_channel=all_bs, serving_cell_index=bs,
                    rbg_index=band.rbg_index, transmissions=transmissions,
                )
                layer_cov = cov[band.layer_ue_position].permute(1, 2, 0, 3, 4).contiguous()
                sinr = _receive_sinr(
                    layer_h, band.precoder, plan.tx_power_w,
                    plan.noise_power_w, layer_cov,
                )
                if (tuple(sinr.shape) != (S, right - left,
                                        len(band.layer_ue_position))
                        or not bool(torch.isfinite(sinr).all())
                        or bool((sinr < 0).any())):
                    raise RuntimeError('Invalid scheduled-cell SINR')
                pieces.append(sinr)
            sinr = torch.cat(pieces, dim=1)
            sinrs.append(sinr)
        result[bs] = ActualGrantSINR(tuple(sinrs))
    return result
