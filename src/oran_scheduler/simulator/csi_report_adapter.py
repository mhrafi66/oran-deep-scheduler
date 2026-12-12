"""Phase VI Slice 5A: causal, explicitly PROVISIONAL ideal-SVD report adapter.

Consumes a PUBLISHED IdealSVDCSIData report, never a true-current channel H.
Returns canonical CPU PublishedRadioTensors accepted by Phase4TensorBuilder.

Rate-to-CQI and age-to-error mappings are exploratory proxies, NOT a calibrated
3GPP CQI/PMI reporting model or end-to-end measured PHY features. Unavailable
nominal payload, quantizer, CQI-delta and interference fields stay 0 and MUST
be replaced before a final comparative paper performance claim.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch

from oran_scheduler.simulator.phase4_observation import PublishedRadioTensors


@torch.no_grad()
def svd_report_to_radio(
    *, report: object, local_to_global: Mapping[int, int],
    admitted_ues: Sequence[int], report_tti: int, decision_tti: int,
    power_per_subcarrier_w: float, noise_per_subcarrier_w: float,
    batch_index: int = 0,
    rbg_sc_spans: tuple[tuple[int, int], ...] | None = None,
) -> PublishedRadioTensors:
    """Map published, report-time SVD into 40-UE/18-RBG causal features.

    `local_to_global` identities refer to the *reported CSI's* global UE axis.
    This function has intentionally NO current_h_freq argument.
    """
    if any(type(v) is not int or v < 0 for v in (report_tti, decision_tti, batch_index)):
        raise ValueError('Report/decision clocks and batch must be nonnegative integers')
    if report_tti > decision_tti:
        raise ValueError('Future CSI report would leak channel information')
    if any(not math.isfinite(float(x)) or float(x) <= 0
           for x in (power_per_subcarrier_w, noise_per_subcarrier_w)):
        raise ValueError('Radio power and noise must be positive and finite')
    ids = tuple(admitted_ues)
    if len(set(ids)) != len(ids) or any(type(u) is not int or u < 0 or u >= 40 for u in ids):
        raise ValueError('Invalid admitted full-pool local UE identities')
    if any(type(u) is not int or u not in ids or type(g) is not int or g < 0
           for u, g in local_to_global.items()):
        raise ValueError('Local report mapping refers to nonadmitted UE')
    if len(set(local_to_global.values())) != len(local_to_global):
        raise ValueError('Duplicated global UE identity in report mapping')

    ranks = getattr(report, 'recommended_rank', None)
    singular = getattr(report, 'singular_values', None)
    directions = getattr(report, 'precoder_directions', None)
    if not all(isinstance(t, torch.Tensor) for t in (ranks, singular, directions)):
        raise TypeError('Published report needs rank, singular values and precoder directions')
    if (ranks.ndim != 2 or singular.ndim != 4 or directions.ndim != 5
            or singular.shape[:3] != directions.shape[:3]
            or singular.shape[:2] != ranks.shape
            or singular.shape[2] != 18 or singular.shape[3] < 2
            or directions.shape[3] < 2 or directions.shape[-1] < 2):
        raise ValueError('Wrong published SVD report geometry')
    if any(t.device != ranks.device for t in (singular, directions)):
        raise ValueError('Published report tensors have mismatched devices')
    if not torch.is_complex(directions) or not torch.is_floating_point(singular):
        raise TypeError('Reported precoder directions must be complex and SVD values real')
    if (not bool(torch.isfinite(singular).all()) or
        not bool(torch.isfinite(directions).all()) or
        not bool(((ranks == 1) | (ranks == 2)).all()) or
        bool((singular < 0).any())):
        raise ValueError('Invalid published SVD values/ranks')
    batch, physical_ues = ranks.shape
    if batch_index >= batch or any(g >= physical_ues for g in local_to_global.values()):
        raise ValueError('Report UE identity outside its physical channel grid')
    if rbg_sc_spans is None:
        rbg_sc_spans = tuple((12 * m, 12 * (m + 1)) for m in range(18))
    if (len(rbg_sc_spans) != 18 or any(
        type(a) is not int or type(b) is not int or a < 0 or b <= a or
        (b - a) % 12 != 0 or (b - a) > 16*12
        for a, b in rbg_sc_spans
    ) or any(rbg_sc_spans[m][1] != rbg_sc_spans[m+1][0] for m in range(17))):
        raise ValueError('Invalid RBG subcarrier spans')
    published_spans = getattr(report, 'rbg_subcarrier_spans', None)
    if published_spans is not None and published_spans != rbg_sc_spans:
        raise ValueError('Report and feature RBG geometry do not match')

    device = ranks.device
    ue_radio = torch.zeros(40, 4, device=device)
    reported = torch.zeros(40, dtype=torch.bool, device=device)
    edge = torch.zeros(40, 18, 8, device=device)
    edge_valid = torch.zeros(40, 18, dtype=torch.bool, device=device)
    pair = torch.zeros(18, 40, 40, 4, device=device)
    rbg = torch.zeros(18, 6, device=device)
    age = min(32, decision_tti - report_tti) / 32.
    bandwidth = torch.tensor([((b-a)/12) for a,b in rbg_sc_spans], device=device)
    rbg[:,0] = bandwidth / 16.
    rbg[:,1] = (torch.arange(18, device=device, dtype=torch.float32) + .5) / 18.
    rbg[:,2] = 1.  # Reservation masks are applied by Phase4TrainingWorld.
    # rbg[:,5] remains zero: measured interference not available from ideal SVD.

    local = sorted(local_to_global)
    if local:
        physical = [local_to_global[u] for u in local]
        idx = torch.tensor(physical, dtype=torch.long, device=device)
        ss = singular[batch_index].index_select(0, idx)[:, :, 0].float()
        # SOLO / no-interference SVD proxy: not a calibrated CQI or TB payload.
        se = torch.log2(1. + ss.square() * (
            float(power_per_subcarrier_w) / float(noise_per_subcarrier_w)))
        se_norm = (se / 8.).clamp(0., 1.)
        cqi_proxy = se_norm   # deterministic uncalibrated 4-bit CQI proxy / 15
        selected_rank = ranks[batch_index].index_select(0, idx).float()
        local_idx = torch.tensor(local, dtype=torch.long, device=device)
        reported[local_idx] = True
        ue_radio[local_idx,0] = se_norm.mean(dim=1)
        ue_radio[local_idx,1] = cqi_proxy.mean(dim=1)
        ue_radio[local_idx,2] = selected_rank / 2.
        ue_radio[local_idx,3] = age
        edge[local_idx,:,0] = cqi_proxy
        edge[local_idx,:,2] = age
        edge[local_idx,:,3] = age   # stale-report risk proxy, NOT measured error
        edge[local_idx,:,5] = 1.
        edge[local_idx,:,7] = 1.
        edge_valid[local_idx] = True

        # Full 40-pool pair features use *reported* rank subspaces only.
        v = directions[batch_index].index_select(0, idx)[:,:,:2,:]
        v = v.permute(1,0,2,3).contiguous()  # [RBG,N,layer,TX]
        gram = torch.einsum('muat,mvbt->muvab',v.conj(),v)
        rank_i = selected_rank.long()
        keep = torch.arange(2, device=device)[None,:] < rank_i[:,None]
        mask = keep[None,:,None,:,None] & keep[None,None,:,None,:]
        gram = gram.masked_fill(~mask,0)
        frobenius = gram.abs().square().sum((-1,-2)) / torch.minimum(
            rank_i[:,None], rank_i[None,:]).to(torch.float32)[None,:,:]
        largest = torch.linalg.svdvals(gram)[...,0].square()
        # One scatter per feature instead of thousands of GPU scalar launches
        # for every 40-UE cell and physical boundary.
        left,right = local_idx[:,None],local_idx[None,:]
        pair[:,left,right,0] = frobenius.real.clamp(0.,1.)
        pair[:,left,right,1] = largest.real.clamp(0.,1.)
        pair[:,left,right,2] = 1.

    result = PublishedRadioTensors(
        report_tti, ue_radio.cpu(), reported.cpu(), edge.cpu(),
        edge_valid.cpu(), pair.cpu(), rbg.cpu(),
        'published:ideal-svd-uncalibrated-proxy-slice5a',
    )
    result.validate(decision_tti, num_ues=40, num_rbgs=18)
    return result
