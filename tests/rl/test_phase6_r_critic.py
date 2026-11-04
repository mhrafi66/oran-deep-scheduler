"""Full-pool local V64 contract checks; fixtures are explicitly NOT Sionna."""
from dataclasses import replace
import pytest
import torch
from oran_scheduler.rl.phase6_r_critic import RPrefixValueInput,RFullPoolV64,USERS,RBGS,COMPONENTS
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors


def example(*,ids=(0,2,5),eligible=(0,2,5),stage=0,order=None):
    ue=torch.zeros(40,16)
    packet=torch.zeros(40,4,14)
    packet_valid=torch.zeros(40,4,dtype=torch.bool)
    history=torch.zeros(40,8,6)
    history_valid=torch.zeros(40,8,dtype=torch.bool)
    edge=torch.zeros(40,18,8)
    edge_valid=torch.zeros(40,18,dtype=torch.bool)
    pair=torch.zeros(18,40,40,4)
    rbg=torch.zeros(18,6)
    rbg[:,2]=1
    ue_valid=torch.zeros(40,dtype=torch.bool)
    elig=torch.zeros(40,dtype=torch.bool)
    for i,u in enumerate(ids):
        ue_valid[u]=True
        elig[u]=(u in eligible)
        ue[u,0]=.1*(i+1)
        ue[u,10]=(.5 if i%2==0 else 1.)
        packet_valid[u,0]=True
        packet[u,0,0]=.2+.01*i
        history_valid[u,0]=True
        history[u,0,0]=.25+i*.01
        edge_valid[u,:]=True
        edge[u,:,0]=.1+.1*i
        edge[u,:,5]=1
    for a in ids:
        for b in ids:
            if a!=b:
                pair[:,a,b,0]=.3
                pair[:,a,b,2]=1
    tensor=Phase4CausalTensors(tti_index=4,ue=ue,packet=packet,packet_valid=packet_valid,
        history=history,history_valid=history_valid,edge=edge,edge_valid=edge_valid,
        pair=pair,rbg=rbg,global_features=torch.zeros(12),prefix=torch.zeros(18,10,5),
        ue_valid=ue_valid,eligible=elig,radio_complete=True,report_tti=2,
        radio_source_id='published:synthetic-critic-fixture-not-sionna')
    incidence=torch.zeros(18,40,dtype=torch.bool)
    if stage:
        incidence[0,ids[0]]=True
    result=RPrefixValueInput(tensor,incidence,torch.zeros(18,dtype=torch.bool),stage)
    result.validate()
    return result


def model():
    torch.manual_seed(204)
    return RFullPoolV64()


def test_44_outputs_and_mask():
    e=example()
    v=model()(e)
    assert v.shape==(COMPONENTS,)
    assert torch.isfinite(v).all()
    assert not v[1+1]
    mask=RFullPoolV64.value_mask(e)
    assert mask.shape==(44,)
    assert mask.sum().item()==7  # reward, 3 UE, 3 class
    assert mask[1] and mask[3] and mask[6] and not mask[2]


def test_critic_sees_unshortlisted_admitted_ue():
    e=example(ids=(0,2,5,33),eligible=(0,2,5,33))
    m=model()
    with torch.no_grad():
        baseline=m(e)
        changed_ue=e.full.ue.clone()
        changed_ue[33,0]=.97  # omitted by the 10-UE actor shortlist
        changed=replace(e,full=replace(e.full,ue=changed_ue))
        value=m(changed)
    assert not torch.allclose(baseline,value,atol=1e-7)
    assert value[34].isfinite()
    assert RFullPoolV64.value_mask(e)[34]


def test_same_stage_different_committed_prefix_changes_value():
    e=example(stage=1)
    changed=e.incidence.clone()
    changed[0,0]=False
    changed[0,2]=True
    b=replace(e,incidence=changed)
    m=model().eval()
    with torch.no_grad():
        x=m(e)
        y=m(b)
    assert not torch.allclose(x,y,atol=1e-8)


def test_prefix_changes_value_without_future_action_leakage():
    e=example(stage=0)
    a=example(stage=1)
    m=model().eval()
    with torch.no_grad():
        va=m(e)
        vb=m(a)
    assert not torch.allclose(va,vb,atol=1e-8)
    assert torch.equal(e.incidence,torch.zeros_like(e.incidence))
    assert a.incidence.sum()==1


def test_reject_invalid_inputs():
    e=example()
    with pytest.raises(RuntimeError,match='Missing report'):
        replace(e,full=replace(e.full,radio_complete=False)).validate()
    with pytest.raises(ValueError,match='arrived radio'):
        replace(e,full=replace(e.full,report_tti=5)).validate()
    with pytest.raises(ValueError,match='published provenance'):
        replace(e,full=replace(e.full,radio_source_id='private:trueH')).validate()
    bad=torch.zeros(18,40,dtype=torch.bool)
    bad[0,20]=True
    with pytest.raises(ValueError,match='unadmitted'):
        replace(e,incidence=bad,stage=1).validate()
    with pytest.raises(ValueError,match='completed stages'):
        replace(e,incidence=example(stage=1).incidence,stage=0).validate()


def test_no_index_specific_ue_cost_head_parameters():
    m=model()
    assert m.ue_cost_head[0].in_features==128
    assert m.ue_cost_head[-1].out_features==1
    assert m.reward_head[-1].out_features==1
    assert m.class_head[-1].out_features==3
    assert not any('embedding' in name.lower() for name,_ in m.named_parameters())


def test_cost_loss_masks_padding_and_detaches_targets():
    e=example()
    m=model()
    pred=m(e)
    target=torch.ones(44,requires_grad=True)
    target.data[2]=10000  # padded UE index 1
    loss=m.masked_mse(pred,target,m.value_mask(e))
    loss.backward()
    assert target.grad is None
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert any(p.grad.abs().sum().item()>0 for p in m.parameters() if p.grad is not None)


def test_fullpool_permutation_equivariance():
    e=example(ids=(0,2,5,33),eligible=(0,2,5,33),stage=1)
    m=model().eval()
    perm=list(range(40))
    perm[0],perm[33]=perm[33],perm[0]
    perm=torch.tensor(perm)
    p=e.full
    pp=replace(p,
        ue=p.ue[perm],packet=p.packet[perm],packet_valid=p.packet_valid[perm],
        history=p.history[perm],history_valid=p.history_valid[perm],
        edge=p.edge[perm],edge_valid=p.edge_valid[perm],
        pair=p.pair[:,perm][:,:,perm],ue_valid=p.ue_valid[perm],eligible=p.eligible[perm])
    ee=RPrefixValueInput(pp,e.incidence[:,perm],e.stopped,e.stage)
    with torch.no_grad():
        before=m(e)
        after=m(ee)
    assert torch.allclose(before[0],after[0],atol=2e-5,rtol=2e-5)
    assert torch.allclose(before[41:],after[41:],atol=2e-5,rtol=2e-5)
    assert torch.allclose(before[1:41][perm],after[1:41],atol=2e-5,rtol=2e-5)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_forward_and_backward_device(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('Allocated CUDA GPU required')
    e=example(stage=1).to(device)
    m=model().to(device).train()
    val=m(e)
    target=val.detach()+torch.linspace(-.1,.1,44,device=device)
    loss=m.masked_mse(val,target,m.value_mask(e))
    loss.backward()
    assert loss.isfinite()
    assert sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)>0
