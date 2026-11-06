"""Slice 5A: strictly report-only radio feature derivation (synthetic SVD input)."""
from types import SimpleNamespace
import pytest
import torch
from oran_scheduler.simulator.phase6_r_report_adapter import svd_report_to_radio


def mock_report():
    ranks = torch.ones(1,3,dtype=torch.long)
    s = torch.ones(1,3,18,2)
    v = torch.zeros(1,3,18,2,4,dtype=torch.complex64)
    v[0,0,:,0,0] = 1
    v[0,0,:,1,2] = 1
    v[0,1,:,0,1] = 1
    v[0,1,:,1,2] = 1
    v[0,2,:,0,0] = 1
    v[0,2,:,1,2] = 1
    return SimpleNamespace(recommended_rank=ranks,singular_values=s,precoder_directions=v)


def radio(**kw):
    args=dict(report=mock_report(),local_to_global={0:0,1:1,4:2},admitted_ues=(0,1,2,4),
              report_tti=0,decision_tti=3,power_per_subcarrier_w=1.,noise_per_subcarrier_w=1.)
    args.update(kw)
    return svd_report_to_radio(**args)


def test_report_only_shapes_masks_and_provenance():
    r=radio()
    assert r.report_tti==0 and r.source_id.startswith('published:')
    assert r.ue_radio.shape==(40,4)
    assert r.edge.shape==(40,18,8)
    assert r.pair.shape==(18,40,40,4)
    assert r.edge_valid[0].all() and r.edge_valid[1].all() and r.edge_valid[4].all()
    assert not r.edge_valid[2].any()
    assert not r.report_valid[2]
    assert not r.ue_radio[2].any()
    assert r.ue_radio[0,3].item()==pytest.approx(3/32)
    assert r.pair[0,0,4,0].item()==pytest.approx(1.)
    assert r.pair[0,0,1,0].item()==pytest.approx(0.)
    assert r.pair[0,0,1,2].item()==1
    assert r.pair[:,2].count_nonzero()==0
    assert r.rbg[:,2].eq(1.).all()
    assert r.rbg[:,5].eq(0.).all()  # unknown reported interference


def test_does_not_consult_live_channel_or_future_report():
    with pytest.raises(ValueError, match='Future CSI'):
        radio(report_tti=9,decision_tti=3)
    with pytest.raises(ValueError, match='nonadmitted'):
        radio(local_to_global={9:0})
    with pytest.raises(ValueError, match='Duplicated'):
        radio(local_to_global={0:1,4:1})
    with pytest.raises(ValueError, match='outside'):
        radio(local_to_global={0:5})
    with pytest.raises(ValueError, match='RBG subcarrier spans'):
        radio(rbg_sc_spans=tuple((x*192,(x+1)*192) for x in range(17)))


def test_no_implicit_user_report_for_missing_mapping():
    r=radio(local_to_global={})
    assert not r.report_valid.any()
    assert not r.edge_valid.any()
    assert not r.pair.any()
    assert torch.all(r.rbg[:,2] == 1)


def test_report_rank_two_and_subspace_symmetry():
    rep=mock_report()
    rep.recommended_rank[0,1]=2
    r=radio(report=rep)
    assert r.ue_radio[1,2].item()==1.
    assert torch.allclose(r.pair[...,0],r.pair[...,0].transpose(1,2))
    assert torch.allclose(r.pair[...,1],r.pair[...,1].transpose(1,2))


def test_ragged_final_rbg_with_explicit_spans():
    spans=tuple((i*192,(i+1)*192) for i in range(17))+((17*192,17*192+12),)
    rep=mock_report()
    rep.rbg_subcarrier_spans=spans
    r=radio(report=rep,rbg_sc_spans=spans)
    assert r.rbg[0,0].item()==1.
    assert r.rbg[17,0].item()==pytest.approx(1/16)
    with pytest.raises(ValueError,match='geometry'):
        radio(report=rep)
