"""Real Sionna path: runs only when Sionna is installed (prefer cuda:0)."""
import pytest
import torch

from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_causal_phy import (
    freeze_transmitter_from_report,
    decode_frozen_plan,
    finalize_causal_whole_grant_links,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires allocated CUDA GPU')
def test_real_sionna_report_based_precoder_and_mcs_are_nonanticipating():
    pytest.importorskip('sionna')
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    device = 'cuda:0'
    generator = torch.Generator(device=device).manual_seed(62)
    # Small 2-UE, two-cell complex channel; reports intentionally fixed.
    real = torch.randn((1,2,2,2,4,1,216),generator=generator,device=device)
    imag = torch.randn((1,2,2,2,4,1,216),generator=generator,device=device)
    channel = torch.complex(real,imag) * 0.25
    snap = channel[0,:,:,0,:,0,:].permute(0,2,1,3).reshape(2,18,12,2,4)[:,:,6]
    # The reported receive direction is a unit vector along RX antenna zero.
    eff = torch.zeros((1,2,18,2,4),dtype=snap.dtype,device=device)
    eff[0,:,:,0,:] = snap[:,:,0,:]
    csi = type('ReportedCSI',(),{
        'csi_snapshot':snap.unsqueeze(0),
        'effective_channels':eff,
        'recommended_rank':torch.ones((1,2),dtype=torch.long,device=device),
    })()
    actions=torch.full((2,18),-1,dtype=torch.long,device=device)
    actions[0,:2]=0
    actions[1,0]=1
    plan=freeze_transmitter_from_report(
        allocation=CellAllocation(actions),candidate_ues=torch.arange(2,device=device),
        reported_csi=csi,report_tti=0,decision_tti=1,
        subcarriers_per_rbg=12,serving_cell_index=0,
        tx_power_w=1.0,noise_power_w=0.1,
    )
    actual=decode_frozen_plan(plan,current_h_freq=channel,physical_tti=1)
    changed=channel.clone()
    changed[:,0,:,0,:,:,:]*=0.1
    alternate=decode_frozen_plan(plan,current_h_freq=changed,physical_tti=1)
    cfg=LinkAdaptationConfig(device=device)
    link_a=finalize_causal_whole_grant_links(plan=plan,outcome=actual,config=cfg)
    link_b=finalize_causal_whole_grant_links(plan=plan,outcome=alternate,config=cfg)
    assert set(link_a)==set(link_b)=={0,1}
    assert all(link_a[k].mcs_index==link_b[k].mcs_index for k in link_a)
    assert any(not torch.allclose(x,y) for x,y in zip(actual.band_sinrs,alternate.band_sinrs))
    assert all(0<=x.tbler<=1 for x in link_a.values())
