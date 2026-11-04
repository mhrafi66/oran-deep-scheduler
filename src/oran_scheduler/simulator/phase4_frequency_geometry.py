"""Phase V Round 5: exact PRB-to-frequency spans, including the partial last RBG.

No channel data or policy decisions belong here. The NR grant assembler and
transmit/receive paths must consume this *same* immutable BWP geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from oran_scheduler.simulator.service_aware_nr_grants import NRBandwidthPart

if TYPE_CHECKING:
    from oran_scheduler.simulator.phase4_causal_phy import FrozenTransmitPlan


@dataclass(frozen=True)
class Phase4FrequencyGeometry:
    bandwidth: NRBandwidthPart
    subcarriers_per_prb: int = 12

    def __post_init__(self) -> None:
        if type(self.subcarriers_per_prb) is not int or self.subcarriers_per_prb != 12:
            raise ValueError('Phase IV uses exactly 12 subcarriers per PRB')
        if self.bandwidth.num_rbgs != 18:
            raise ValueError('Phase IV policy has exactly 18 RBG action branches')
        if (self.bandwidth.num_prbs, self.bandwidth.rbg_size_prbs,
            self.bandwidth.bwp_start_prb) not in ((18, 1, 0), (273, 16, 0)):
            raise ValueError('Only declared 18/273-PRB BWP geometries are certified')

    @property
    def sc_spans(self) -> tuple[tuple[int, int], ...]:
        return tuple((start * 12, stop * 12)
                     for start, stop in self.bandwidth.rbg_prb_spans)

    @property
    def num_subcarriers(self) -> int:
        return self.bandwidth.num_prbs * 12

    @property
    def nominal_sc_per_rbg(self) -> int:
        return max(stop - start for start, stop in self.sc_spans)

    def validate_h(self, h: object) -> None:
        if not hasattr(h, 'shape') or len(h.shape) != 7:
            raise ValueError('Channel must have [B,UE,RX,BS,TX,symbol,SC] shape')
        if int(h.shape[-1]) != self.num_subcarriers:
            raise ValueError('Simulated channel bandwidth disagrees with BWP geometry')


def resolve_sc_spans(
    num_rbgs: int, uniform_sc_per_rbg: int,
    spans: tuple[tuple[int,int], ...] | None,
) -> tuple[tuple[int,int], ...]:
    if type(num_rbgs) is not int or num_rbgs != 18:
        raise ValueError('Expected exactly 18 RBGs')
    if type(uniform_sc_per_rbg) is not int or uniform_sc_per_rbg <= 0:
        raise ValueError('Invalid nominal RBG width')
    if spans is None:
        return tuple((r*uniform_sc_per_rbg, (r+1)*uniform_sc_per_rbg)
                     for r in range(num_rbgs))
    if not isinstance(spans, tuple) or len(spans) != num_rbgs:
        raise ValueError('Expected an immutable span tuple for all 18 RBGs')
    before = 0
    for pair in spans:
        if (not isinstance(pair, tuple) or len(pair) != 2
                or any(type(v) is not int for v in pair)
                or pair[0] != before or pair[1] <= pair[0]):
            raise ValueError('Subcarrier spans must be contiguous, increasing and nonempty')
        before = pair[1]
    if max(stop-start for start, stop in spans) != uniform_sc_per_rbg:
        raise ValueError('Nominal RBG width disagrees with explicit spans')
    return spans


def plan_sc_spans(plan: 'FrozenTransmitPlan') -> tuple[tuple[int,int], ...]:
    return resolve_sc_spans(plan.num_rbgs, plan.subcarriers_per_rbg,
                            plan.rbg_subcarrier_spans)

@dataclass(frozen=True)
class RaggedIdealSVDReport:
    """Published ideal-SVD surrogate tagged with the report-time BWP.

    The tag prevents accidental mismatches. This is not a 3GPP PMI estimator.
    """
    csi: object
    rbg_subcarrier_spans: tuple[tuple[int,int], ...]
    source_id: str = 'published:ragged-ideal-SVD-surrogate'

    def __getattr__(self, key: str):
        return getattr(self.csi, key)


@torch.no_grad()
def build_ragged_ideal_svd_report(
    *, reported_h_freq, serving_bs, geometry: Phase4FrequencyGeometry,
    tx_power_per_subcarrier_w: float, noise_power_per_subcarrier_w: float,
):
    """Explicit ideal-SVD *reported-frame* surrogate on one SC per RBG.

    This does not claim a 3GPP pilot/PMI estimator. Wideband rank estimates
    use RBG-size-weighted surrogate rates so the final one-PRB band is not
    counted as if it occupied 16 PRBs. Only the supplied *reported* frame is
    read; the PHY decoder receives actual H independently.
    """
    import torch
    from oran_scheduler.phy.csi import compute_ideal_svd_csi

    geometry.validate_h(reported_h_freq)
    h = reported_h_freq
    if not torch.is_complex(h) or not torch.isfinite(h).all():
        raise ValueError('Reported channels must be finite complex samples')
    if not isinstance(serving_bs, torch.Tensor) or serving_bs.shape != h.shape[:2]:
        raise ValueError('Serving BS labels must match [batch,UE]')
    if serving_bs.device != h.device or serving_bs.dtype != torch.long:
        raise ValueError('Serving BS labels must be torch.long on the channel device')
    if torch.any(serving_bs < 0) or torch.any(serving_bs >= h.shape[3]):
        raise ValueError('Serving BS index out of range')
    power = float(tx_power_per_subcarrier_w)
    noise = float(noise_power_per_subcarrier_w)
    if not (0 < power < float('inf') and 0 < noise < float('inf')):
        raise ValueError('Invalid report-side power and thermal noise')
    samples = []
    for start, stop in geometry.sc_spans:
        mid = start + (stop-start)//2
        # [B,UE,BS,RX,TX], one REPORT-frame sample per RBG.
        bs_samples = h[..., 0, mid].permute(0,1,3,2,4).contiguous()
        b_idx = torch.arange(h.shape[0], device=h.device)[:,None]
        u_idx = torch.arange(h.shape[1], device=h.device)[None,:]
        samples.append(bs_samples[b_idx,u_idx,serving_bs])
    representative = torch.stack(samples, dim=2)
    modes = torch.linalg.svdvals(representative)[...,:2].real.square()
    if modes.shape[-1] < 2:
        raise ValueError('Rank-2 reporting requires two channel spatial modes')
    score1 = torch.log2(1 + (power/noise)*modes[...,0])
    score2 = torch.log2(1 + (power/(2*noise))*modes[...,0]) + \
             torch.log2(1 + (power/(2*noise))*modes[...,1])
    weights = torch.tensor([stop-start for start,stop in geometry.sc_spans],
                           device=h.device,dtype=score1.dtype)
    csi = compute_ideal_svd_csi(
        h_serving_rbg=representative[:,:,:,None,None,:,:],
        rank1_rbg_score=score1 * weights,
        rank2_rbg_score=score2 * weights,
    )
    return RaggedIdealSVDReport(csi, geometry.sc_spans)
