"""Slice 3 network critic: synthetic causal fixtures, not generated Sionna."""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.rl.phase6_r_critic import RPrefixValueInput
from oran_scheduler.rl.phase6_r_network_critic import (
    NUM_CELLS, RPublishedCellLinks, RJointValueInput, RNetworkV64,
)
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors


def fixture(*, stage=0, active_ues=(0,2,33), device='cpu'):
    ue=torch.zeros(40,16,device=device)
    packets=torch.zeros(40,4,14,device=device)
    pv=torch.zeros(40,4,dtype=torch.bool,device=device)
    history=torch.zeros(40,8,6,device=device)
    hv=torch.zeros(40,8,dtype=torch.bool,device=device)
    edge=torch.zeros(40,18,8,device=device)
    ev=torch.zeros(40,18,dtype=torch.bool,device=device)
    pair=torch.zeros(18,40,40,4,device=device)
    rbg=torch.zeros(18,6,device=device)
    rbg[:,2]=1
    valid=torch.zeros(40,dtype=torch.bool,device=device)
    eligible=torch.zeros(40,dtype=torch.bool,device=device)
    for i,u in enumerate(active_ues):
        valid[u]=eligible[u]=True
        ue[u,0]=.1+.1*i
        ue[u,10]=.5
        pv[u,0]=hv[u,0]=True
        packets[u,0,0]=.25+.1*i
        history[u,0,0]=.25+.1*i
        ev[u,:]=True
        edge[u,:,0]=.1+.1*i
        edge[u,:,5]=1
    for i in active_ues:
        for j in active_ues:
            if i!=j:
                pair[:,i,j,0]=.3
                pair[:,i,j,2]=1
    p=Phase4CausalTensors(tti_index=6,ue=ue,packet=packets,packet_valid=pv,
         history=history,history_valid=hv,edge=edge,edge_valid=ev,pair=pair,rbg=rbg,
         global_features=torch.zeros(12,device=device),
         prefix=torch.zeros(18,10,5,device=device),ue_valid=valid,eligible=eligible,
         radio_complete=True,report_tti=4,radio_source_id='published:synthetic-network-fixture')
    incidence=torch.zeros(18,40,dtype=torch.bool,device=device)
    if stage:
        incidence[0,active_ues[0]]=True
    local=RPrefixValueInput(p,incidence,torch.zeros(18,dtype=torch.bool,device=device),stage)
    cells=[]
    for cell_id in range(NUM_CELLS):
        u=p.ue.clone()
        u[active_ues[0],0]+=.01*cell_id
        cells.append(replace(local,full=replace(local.full,ue=u)))
    features=torch.zeros(NUM_CELLS,NUM_CELLS,4,device=device)
    links=torch.zeros(NUM_CELLS,NUM_CELLS,dtype=torch.bool,device=device)
    for i in range(NUM_CELLS):
        for j in range(NUM_CELLS):
            if i!=j:
                links[i,j]=True
                features[i,j,0]=abs(i-j)/NUM_CELLS
                features[i,j,1]=(i+2*j)%11/11
    return RJointValueInput(tuple(cells),RPublishedCellLinks(
        features,links,4,'published:synthetic-interference-fixture'))


def model():
    torch.manual_seed(1284)
    return RNetworkV64().eval()


def test_shape_masks_and_omitted_users():
    inp=fixture()
    m=model()
    with torch.no_grad():
        values=m(inp)
    assert values.shape==(21,44)
    assert torch.isfinite(values).all()
    assert m.value_mask(inp).shape==(21,44)
    assert m.value_mask(inp).sum().item()==21*(1+3+3)
    assert torch.all(values[:,34].isfinite())  # UE id 33, omitted by a 10-UE actor
    assert torch.equal(values[:,2],torch.zeros(21))  # padded UE index 1
    assert m.local.reward_head[-1].out_features==1
    assert len(m.cell_blocks)==2
    assert m.cell_blocks[0].qkv.out_features==192


def test_cell_permutation_equivariance():
    inp=fixture(stage=1)
    m=model()
    perm=torch.arange(NUM_CELLS-1,-1,-1)
    links=replace(inp.links,
        features=inp.links.features[perm][:,perm],
        valid=inp.links.valid[perm][:,perm])
    shuffled=RJointValueInput(tuple(inp.cells[i] for i in perm.tolist()),links,tuple(perm.tolist()))
    with torch.no_grad():
        first=m(inp)
        after=m(shuffled)
    assert torch.allclose(first[perm],after,atol=3e-5,rtol=3e-5)


def test_cross_cell_gradient_and_ue_padding():
    inp=fixture()
    # An entirely different local cell can affect another cell's value
    # through attention, while actor inputs remain strictly local.
    c=list(inp.cells)
    u=c[7].full.ue.detach().clone().requires_grad_()
    c[7]=replace(c[7],full=replace(c[7].full,ue=u))
    x=RJointValueInput(tuple(c),inp.links)
    m=model()
    y=m(x)
    grad=torch.autograd.grad(y[0,0],u,retain_graph=True)[0]
    assert torch.isfinite(grad).all()
    assert grad.abs().sum()>0
    assert y[7,2]==0


def test_prefix_not_future_and_synchronized_time():
    inp=fixture(stage=1)
    inp.validate()
    with pytest.raises(ValueError,match='unique permutation'):
        replace(inp,cell_ids=(0,)*21).validate()
    bad=list(inp.cells)
    bad[4]=replace(bad[4],stage=0,incidence=torch.zeros_like(bad[4].incidence))
    with pytest.raises(ValueError,match='share a physical TTI'):
        RJointValueInput(tuple(bad),inp.links).validate()
    future=replace(inp.links,report_tti=99)
    with pytest.raises(ValueError,match='arrived cell-link'):
        replace(inp,links=future).validate()
    bad_links=replace(inp.links,source_id='private:true-h')
    with pytest.raises(ValueError,match='published provenance'):
        replace(inp,links=bad_links).validate()
    bad_ue=replace(inp.cells[0].full,report_tti=99)
    bad[4]=inp.cells[4]
    bad[0]=replace(inp.cells[0],full=bad_ue)
    with pytest.raises(ValueError,match='arrived radio'):
        RJointValueInput(tuple(bad),inp.links).validate()


def test_missing_vs_valid_zero_links_and_invalid_nonzero():
    inp=fixture()
    v=inp.links.valid.clone()
    z=inp.links.features.clone()
    v[0,1]=False
    z[0,1,:]=0
    links=replace(inp.links,valid=v,features=z)
    replace(inp,links=links).validate()
    z[0,1,0]=.1
    with pytest.raises(ValueError,match='Unreported cell links'):
        replace(inp,links=replace(links,features=z)).validate()
    v[0,0]=True
    with pytest.raises(ValueError,match='Self-interference'):
        replace(inp,links=replace(links,valid=v)).validate()


def test_masked_loss_detach_and_gradients():
    inp=fixture()
    m=model().train()
    pred=m(inp)
    target=pred.detach().clone().requires_grad_()
    target.data += .1
    target.data[:,2]=100000.0  # padded UE cost should not contribute
    mask=m.value_mask(inp)
    loss=m.masked_mse(pred,target,mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert target.grad is None
    assert sum(float(p.grad.abs().sum()) for p in m.cell_blocks.parameters() if p.grad is not None)>0
    assert sum(float(p.grad.abs().sum()) for p in m.local.parameters() if p.grad is not None)>0
    assert m.masked_mse(pred.detach(),target.detach(),mask).item()<1


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_forward_backward_device(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA allocation required')
    inp=fixture(device=device)
    m=model().to(device).train()
    out=m(inp)
    target=out.detach()+.05
    loss=m.masked_mse(out,target,m.value_mask(inp))
    loss.backward()
    assert loss.isfinite()
    assert sum(float(p.grad.abs().sum()) for p in m.cell_blocks.parameters() if p.grad is not None)>0
