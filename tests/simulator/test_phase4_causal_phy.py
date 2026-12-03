"""Round-2 CPU contract tests; production Sionna tests require CHPC."""
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator import phase4_causal_phy as cp


def rzf_stub(eff, alpha):
    # A deterministic test-only beam with nontrivial report dependence.
    beam = eff.conj().T.contiguous()
    return beam / torch.linalg.vector_norm(beam, dim=0, keepdim=True).clamp_min(1e-6)


def receive_stub(h, W, p, n, cov):
    # Test-only post-beam power; no claim of Sionna PHY equivalence.
    product = torch.einsum('sclrt,tk->sclrk', h, W)
    diag = torch.diagonal(product, dim1=2, dim2=4)  # [symbol,sc,rx,layer]
    signal = diag.abs().square().sum(dim=2)
    return signal * (p / W.shape[1]) / n


def covariance_stub(all_bs, serving, power):
    u, symbols, sc, _bs, rx, _tx = all_bs.shape
    return torch.zeros((u,symbols,sc,rx,rx), device=all_bs.device, dtype=all_bs.dtype)


@pytest.fixture(autouse=True)
def avoid_sionna(monkeypatch):
    monkeypatch.setattr(cp, '_rzf', rzf_stub)
    monkeypatch.setattr(cp, '_receive_sinr', receive_stub)
    monkeypatch.setattr(cp, '_actual_interference_cov', covariance_stub)


def setup_two_users():
    # 18 single-PRB diagnostic RBGs, UE0 gets two, UE1 shares RBG0.
    alloc = torch.full((2,18), -1, dtype=torch.long)
    alloc[0,0:2] = 0
    alloc[1,0] = 1
    alloc = CellAllocation(alloc)
    candidate = torch.tensor([0,1],dtype=torch.long)
    snap = torch.empty((1,2,18,1,2),dtype=torch.complex64)
    snap[:,0,:,:,:] = torch.tensor([1.+0.j,0.4+0.j])
    snap[:,1,:,:,:] = torch.tensor([0.3+0.j,1.+0.j])
    eff = torch.zeros((1,2,18,2,2),dtype=torch.complex64)
    eff[:,:,:,0,:] = snap.squeeze(-2)
    csi = SimpleNamespace(csi_snapshot=snap, effective_channels=eff,
                          recommended_rank=torch.ones((1,2),dtype=torch.long))
    true_h = torch.zeros((1,2,1,2,2,1,18),dtype=torch.complex64)
    true_h[0,:,0,0,:,0,:] = snap[0,:,:,0,:].transpose(1,2)
    # Ensure a non-serving BS exists, though its interference is stubbed here.
    return alloc, candidate, csi, true_h


def make_plan(alloc, candidate, csi, **kw):
    return cp.freeze_transmitter_from_report(
        allocation=alloc,candidate_ues=candidate,reported_csi=csi,
        report_tti=0,decision_tti=1,subcarriers_per_rbg=1,
        serving_cell_index=0,tx_power_w=2.0,noise_power_w=0.1,
        **kw,
    )


def fake_blocks(_config):
    def illa(*,sinr,mcs_table_index,mcs_category,return_lowest_available_mcs):
        assert return_lowest_available_mcs and mcs_table_index == 2
        mcs = torch.where(sinr.mean(dim=(1,2,4)) > 2.0,
                          torch.full((1,sinr.shape[3]),10,dtype=torch.long),
                          torch.full((1,sinr.shape[3]),2,dtype=torch.long))
        return mcs, mcs
    def phy(*,mcs_index,sinr,mcs_table_index,mcs_category):
        # BLER is a *function of actual SINR at fixed chosen MCS*.
        mean = sinr.mean(dim=(1,2,4))
        tbler = torch.sigmoid((mcs_index.float()*0.4 - mean))
        return None,None,None,tbler,None
    return phy, illa


CFG = SimpleNamespace(num_slot_ofdm_symbols=14,mcs_table_index=2,mcs_category=1)


def test_report_freezes_precoder_alpha_and_mcs_while_actual_changes():
    allocation, cand, csi, true = setup_two_users()
    plan = make_plan(allocation,cand,csi)
    h1 = true.clone()
    h2 = true.clone()
    # Hidden actual channels diverge, but the reported CSI is unchanged.
    h2[0,0,0,0,:,0,:] *= 0.1
    h2[0,1,0,0,:,0,:] *= 1.6
    result1 = cp.decode_frozen_plan(plan,current_h_freq=h1,physical_tti=1)
    result2 = cp.decode_frozen_plan(plan,current_h_freq=h2,physical_tti=1)
    first = cp.finalize_causal_whole_grant_links(
        plan=plan,outcome=result1,config=CFG,link_blocks_factory=fake_blocks)
    second = cp.finalize_causal_whole_grant_links(
        plan=plan,outcome=result2,config=CFG,link_blocks_factory=fake_blocks)
    assert first.keys() == second.keys() == {0,1}
    assert first[0].assigned_rbgs == second[0].assigned_rbgs == (0,1)
    assert first[1].assigned_rbgs == second[1].assigned_rbgs == (0,)
    assert all(first[c].mcs_index == second[c].mcs_index for c in first)
    assert first[0].tbler != second[0].tbler
    assert first[1].tbler != second[1].tbler
    assert all(b.alpha == 0.05 for b in plan.bands if len(b.layer_ue_position)==1)


def test_changed_report_changes_transmit_beam_even_when_true_h_fixed():
    allocation,candidate,csi,h = setup_two_users()
    p1 = make_plan(allocation,candidate,csi)
    changed = csi.csi_snapshot.clone()
    changed[0,0,0,0] = torch.tensor([0.1+0j,1.0+0j])
    new_eff = csi.effective_channels.clone()
    new_eff[0,0,0,0,:] = changed[0,0,0,0]
    p2 = make_plan(allocation,candidate,SimpleNamespace(
        csi_snapshot=changed,effective_channels=new_eff,recommended_rank=csi.recommended_rank))
    assert not torch.allclose(p1.bands[0].precoder,p2.bands[0].precoder)
    a = cp.decode_frozen_plan(p1,current_h_freq=h,physical_tti=1)
    b = cp.decode_frozen_plan(p2,current_h_freq=h,physical_tti=1)
    assert not torch.allclose(a.band_sinrs[0],b.band_sinrs[0])


def test_wrong_physical_clock_or_identity_rejected():
    allocation,candidate,csi,h = setup_two_users()
    with pytest.raises(ValueError,match='clock'):
        make_plan(allocation,candidate,csi,tti_duration_s=0.001)
    with pytest.raises(ValueError,match='later'):
        cp.freeze_transmitter_from_report(
            allocation=allocation,candidate_ues=candidate,reported_csi=csi,
            report_tti=2,decision_tti=1,subcarriers_per_rbg=1,
            serving_cell_index=0,tx_power_w=2.,noise_power_w=0.1)
    with pytest.raises(ValueError,match='identity'):
        make_plan(allocation,torch.tensor([0,0]),csi)
    plan=make_plan(allocation,candidate,csi)
    with pytest.raises(ValueError,match='TTI'):
        cp.decode_frozen_plan(plan,current_h_freq=h,physical_tti=2)
    with pytest.raises(ValueError,match='geometry'):
        cp.decode_frozen_plan(plan,current_h_freq=h[...,:-1],physical_tti=1)


def test_no_allocation_requires_no_phy_or_sionna_blocks():
    _allocation,candidate,csi,h = setup_two_users()
    empty = CellAllocation(torch.full((2,18),-1,dtype=torch.long))
    plan = make_plan(empty,candidate,csi)
    assert plan.bands == ()
    outcome = cp.decode_frozen_plan(plan,current_h_freq=h,physical_tti=1)
    assert outcome.band_sinrs == ()
    assert cp.finalize_causal_whole_grant_links(plan=plan,outcome=outcome,config=CFG)=={}


def test_received_real_channel_is_not_transmitter_input():
    import inspect
    sig=inspect.signature(cp.freeze_transmitter_from_report)
    assert 'current_h_freq' not in sig.parameters
    assert 'reported_csi' in sig.parameters
    assert 'current_h_freq' in inspect.signature(cp.decode_frozen_plan).parameters


def test_report_can_be_older_than_current_physical_tti():
    alloc,candidate,csi,h = setup_two_users()
    p = cp.freeze_transmitter_from_report(
        allocation=alloc,candidate_ues=candidate,reported_csi=csi,
        report_tti=0,decision_tti=8,subcarriers_per_rbg=1,
        serving_cell_index=0,tx_power_w=2.0,noise_power_w=0.1)
    assert p.decision_tti - p.report_tti == 8
    assert len(cp.decode_frozen_plan(p,current_h_freq=h,physical_tti=8).band_sinrs)==2


def test_forced_retransmission_mcs_overrides_current_predicted_sinr():
    allocation, candidates, csi, true = setup_two_users()
    plan = make_plan(allocation, candidates, csi)
    actual = cp.decode_frozen_plan(plan, current_h_freq=true, physical_tti=1)
    standard = cp.finalize_causal_whole_grant_links(
        plan=plan, outcome=actual, config=CFG, link_blocks_factory=fake_blocks)
    forced = cp.finalize_causal_whole_grant_links(
        plan=plan, outcome=actual, config=CFG, link_blocks_factory=fake_blocks,
        forced_mcs_by_candidate={0: 0, 1: 27})
    assert forced[0].mcs_index == 0 and forced[1].mcs_index == 27
    assert forced[0].assigned_rbgs == standard[0].assigned_rbgs
    assert forced[0].tbler != standard[0].tbler
    with pytest.raises(ValueError, match='Forced HARQ MCS'):
        cp.finalize_causal_whole_grant_links(
            plan=plan, outcome=actual, config=CFG,
            link_blocks_factory=fake_blocks, forced_mcs_by_candidate={9: 3})


def test_missing_edge_raw_storage_cannot_change_any_beam_or_mcs():
    alloc,candidate,report,h=setup_two_users()
    a=make_plan(alloc,candidate,report,missing_edges={(0,0)})
    report.csi_snapshot[:,0,0]*=1234j
    report.effective_channels[:,0,0]*=-987
    b=make_plan(alloc,candidate,report,missing_edges={(0,0)})
    assert a.conservative_candidates==b.conservative_candidates==(0,)
    for x,y in zip(a.bands,b.bands):
        torch.testing.assert_close(x.precoder,y.precoder)
        torch.testing.assert_close(x.predicted_sinr,y.predicted_sinr)
    assert a.bands[0].predicted_sinr[...,0].eq(0).all()
    outcome=cp.decode_frozen_plan(a,current_h_freq=h,physical_tti=1)
    config=SimpleNamespace(num_slot_ofdm_symbols=14,mcs_table_index=2,mcs_category=0)
    for original in (None,7):
        links=cp.finalize_causal_whole_grant_links(plan=a,outcome=outcome,config=config,
                    link_blocks_factory=fake_blocks,forced_mcs_by_candidate={} if original is None else {0:original})
        assert links[0].mcs_index==(2 if original is None else original)
