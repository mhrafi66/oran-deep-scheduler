"""Full-band frequency/PHY boundary contracts; Sionna runs on CHPC separately."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_frequency_geometry import (
    Phase4FrequencyGeometry, resolve_sc_spans, build_ragged_ideal_svd_report,
)
from oran_scheduler.simulator.service_aware_nr_grants import (
    NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion, WholeGrantLink,
)
from oran_scheduler.simulator import phase4_causal_phy as cp
from oran_scheduler.simulator import phase4_coupled_phy as coupled
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell

FULL = Phase4FrequencyGeometry(NRBandwidthPart(273, 16))
REDUCED = Phase4FrequencyGeometry(NRBandwidthPart(18, 1))


def test_exact_fullband_17_full_and_one_partial_rbg():
    spans = FULL.sc_spans
    assert len(spans) == 18
    assert spans[:2] == ((0,192),(192,384))
    assert spans[16] == (3072,3264)
    assert spans[17] == (3264,3276)
    assert tuple(y-x for x,y in spans) == (192,)*17+(12,)
    assert sum(y-x for x,y in spans) == 3276
    assert [i for a,b in spans for i in range(a,b)] == list(range(3276))
    assert REDUCED.sc_spans == tuple((r*12,(r+1)*12) for r in range(18))


def test_fail_closed_on_mismatched_or_noncontiguous_subcarriers():
    spans = FULL.sc_spans
    assert resolve_sc_spans(18,192,spans) == spans
    with pytest.raises(ValueError,match='contiguous'):
        resolve_sc_spans(18,192,spans[:1]+((193,384),)+spans[2:])
    with pytest.raises(ValueError,match='Nominal'):
        resolve_sc_spans(18,12,spans)
    with pytest.raises(ValueError,match='RBG action branches|certified'):
        Phase4FrequencyGeometry(NRBandwidthPart(272,16))
    with pytest.raises(ValueError,match='bandwidth'):
        FULL.validate_h(torch.zeros(1,1,2,2,2,1,216))


def test_last_band_tbs_uses_one_prb_not_sixteen():
    calls=[]
    def tbs(shapes):
        calls.extend(shapes)
        return [8192 for _ in shapes]
    assembler=NRGrantAssembler(bandwidth=FULL.bandwidth,region=PDSCHDataRegion(),
                              channel_num_prbs=273,tbs_backend=tbs)
    al=torch.full((1,18),-1,dtype=torch.long)
    al[0,0]=al[0,17]=0
    links={0:WholeGrantLink(0,(0,17),0,0.1,1)}
    plans=assembler.plan(allocation=CellAllocation(al),queue_ue_by_candidate=(0,),whole_links=links)
    assert len(plans)==1 and plans[0].num_prbs==17
    assert plans[0].data_re==17*assembler.region.data_re_per_prb
    _=assembler.size(plans)
    assert calls==[(0,plans[0].data_re,1)]
    al[0,0]=-1
    plans=assembler.plan(allocation=CellAllocation(al),queue_ue_by_candidate=(0,),
                         whole_links={0:WholeGrantLink(0,(17,),0,0.1,1)})
    assert plans[0].num_prbs==1
    assert plans[0].data_re==assembler.region.data_re_per_prb
    assembler.size(plans)
    assert calls[-1]==(0,assembler.region.data_re_per_prb,1)


@pytest.fixture
def synthetic(monkeypatch):
    torch.manual_seed(12)
    h=torch.complex(torch.randn(1,2,2,2,2,1,3276),
                    torch.randn(1,2,2,2,2,1,3276))
    serving=torch.tensor([[0,1]],dtype=torch.long)
    report=build_ragged_ideal_svd_report(
        reported_h_freq=h,serving_bs=serving,geometry=FULL,
        tx_power_per_subcarrier_w=1.,noise_power_per_subcarrier_w=.1)
    # Deterministic stub only for architectural/geometry contract on CPU;
    # real RZF and MRC are validated by the GPU job.
    def rzf(eff,alpha):
        w=eff.conj().T.contiguous()
        return w/torch.linalg.vector_norm(w,dim=0,keepdim=True).clamp_min(1e-7)
    def receive(h,w,p,n,cov):
        # shape [symbol,sc,layer,RX,TX] -> [symbol,sc,layer]
        x=torch.einsum('sclrt,tk->sclrk',h,w)
        val=x[...,0,0].abs().square()
        return val * (p/w.shape[-1]) / n
    monkeypatch.setattr(cp,'_rzf',rzf)
    monkeypatch.setattr(cp,'_receive_sinr',receive)
    monkeypatch.setattr(coupled,'_receive_sinr',receive)
    al=torch.full((1,18),-1,dtype=torch.long)
    al[0,0]=0; al[0,17]=0
    frozen=cp.freeze_transmitter_from_report(
        allocation=CellAllocation(al),candidate_ues=torch.tensor([0]),
        reported_csi=report,report_tti=0,decision_tti=0,
        subcarriers_per_rbg=192,rbg_subcarrier_spans=FULL.sc_spans,
        serving_cell_index=0,tx_power_w=1.,noise_power_w=.1)
    return h, report, frozen


def test_report_snapshot_rbg17_is_from_real_last_twelve_sc(synthetic):
    h, report, plan = synthetic
    # The exact last-PRB midpoint is SC=3270, not 17*182+91.
    assert torch.equal(report.csi_snapshot[0,0,17], h[0,0,:,0,:,0,3270])
    assert plan.rbg_subcarrier_spans == FULL.sc_spans
    assert report.rbg_subcarrier_spans == FULL.sc_spans
    assert [b.predicted_sinr.shape[1] for b in plan.bands] == [192,12]
    assert plan.subcarriers_per_rbg==192


def test_fullband_coupled_receiver_and_order_invariance(synthetic):
    h, _, plan = synthetic
    tx={0:plan,1:SilentCell(1,0)}
    out=coupled.decode_coupled_frozen_plans(
        transmissions=tx,current_h_freq=h,physical_tti=0)
    assert [v.shape[1] for v in out[0].band_sinrs]==[192,12]
    rev=coupled.decode_coupled_frozen_plans(
        transmissions=dict(reversed(list(tx.items()))),current_h_freq=h,physical_tti=0)
    assert all(torch.equal(x,y) for x,y in zip(out[0].band_sinrs,rev[0].band_sinrs))
    h2=h.clone(); h2[..., 3264:]*=.25
    different=coupled.decode_coupled_frozen_plans(
        transmissions=tx,current_h_freq=h2,physical_tti=0)
    assert torch.equal(out[0].band_sinrs[0],different[0].band_sinrs[0])
    assert not torch.equal(out[0].band_sinrs[1],different[0].band_sinrs[1])


def test_mixed_fullband_reduced_plans_rejected_before_phy(synthetic):
    h, _, plan = synthetic
    other=replace(plan,serving_cell_index=1, candidate_ues=(1,),
                  rbg_subcarrier_spans=REDUCED.sc_spans,subcarriers_per_rbg=12,
                  bands=())
    with pytest.raises(ValueError,match='geometry'):
        coupled.decode_coupled_frozen_plans(
            transmissions={0:plan,1:other},current_h_freq=h,physical_tti=0)


def test_fullband_rejects_stale_or_wrong_report_geometry(synthetic):
    h, report, _ = synthetic
    allocation=torch.full((1,18),-1,dtype=torch.long)
    allocation[0,17]=0
    spoofed=SimpleNamespace(csi_snapshot=report.csi_snapshot,
             effective_channels=report.effective_channels,
             recommended_rank=report.recommended_rank,
             rbg_subcarrier_spans=REDUCED.sc_spans)
    with pytest.raises(ValueError,match='report RBG frequency geometry'):
        cp.freeze_transmitter_from_report(
            allocation=CellAllocation(allocation),candidate_ues=torch.tensor([0]),
            reported_csi=spoofed,report_tti=0,decision_tti=0,
            subcarriers_per_rbg=192,rbg_subcarrier_spans=FULL.sc_spans,
            serving_cell_index=0,tx_power_w=1.,noise_power_w=.1)
