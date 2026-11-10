"""Deterministic math-contract tests, not a claim of full Sionna training."""
import math
import pytest
import torch
from torch import nn
from oran_scheduler.rl.portfolio.learning_core import (
    network_lagrangian,projected_fresh_cohort_duals,s_twin_bellman_target,
    s_twin_q_loss,s_polyak_update,s_mpo_objectives,
    exact_masked_categorical_kl,w_vmpo_objectives,
    x_component_ppo_loss,t_hierarchical_ppo_loss,
    p_expert_iteration_batch_loss,p_observation_only_value_loss,
)
from oran_scheduler.rl.portfolio.t_subset import subset_sample,subset_kl,subset_entropy


def _world(b=2,c=21):
    r=torch.zeros(b,c);r[:,0]=0.5;r[:,1]=1.0
    cost=torch.zeros(b,c,43);cost[:,0,0]=.2
    lam=torch.zeros(c,43);lam[0,0]=.5
    return r,cost,lam


def test_C4_network_and_immutable_lambda():
    r,c,l=_world();l.requires_grad_()
    x=network_lagrangian(r,c,l)
    assert x.shape==(2,)
    assert x[0].item()==pytest.approx((1.5-0.1)/21)
    assert not x.requires_grad  # all inputs except frozen dual are constants
    assert l.grad is None
    with pytest.raises(ValueError,match='Negative'):
        network_lagrangian(r,c,-torch.ones_like(l))


def test_C6_only_four_closed_cohorts_and_preserve_frozen():
    l=torch.zeros(21,43)
    c=torch.ones(4,21,43)
    x=projected_fresh_cohort_duals(l,c)
    assert x.shape==l.shape and torch.allclose(x,torch.full_like(l,.01))
    assert l.sum()==0
    with pytest.raises(ValueError,match='four fresh'):
        projected_fresh_cohort_duals(l,c[:3])


def test_S4_twin_target_terminal_and_no_gradient():
    r,c,l=_world();r.requires_grad_()
    q=torch.tensor([[[5.,4.],[9.,2.],[5.,3.],[1.,10.]],
                    [[1.,1.],[3.,3.],[4.,4.],[5.,5.]]],requires_grad=True)
    done=torch.tensor([False,True])
    y=s_twin_bellman_target(r,c,l,q,done)
    assert y.shape==(2,)
    assert y[0].item()==pytest.approx((1.5-.1)/21+(4+2+3+1)/4)
    assert y[1].item()==pytest.approx((1.5-.1)/21)
    assert not y.requires_grad
    with pytest.raises(ValueError,match='four twin'):
        s_twin_bellman_target(r,c,l,q[:,:3],done)


def test_S_q_loss_and_polyak():
    q1=torch.tensor([1.,2.],requires_grad=True)
    q2=torch.tensor([1.,3.],requires_grad=True)
    y=torch.tensor([2.,1.],requires_grad=True)
    loss=s_twin_q_loss(q1,q2,y)
    loss.backward()
    assert q1.grad is not None and q2.grad is not None
    assert y.grad is None
    live=nn.Linear(1,1);target=nn.Linear(1,1)
    with torch.no_grad():
        for p in live.parameters():p.fill_(2.)
        for p in target.parameters():p.fill_(0.)
    s_polyak_update(target,live,.005)
    assert all(torch.allclose(p,torch.full_like(p,.01)) for p in target.parameters())


def test_S_MPO_ref_KL_and_stopped_Q():
    q=torch.tensor([[[2.,3.],[1.,-1.],[4.,4.]],[[0.,2.],[3.,4.],[1.,2.]]],requires_grad=True)
    lp=torch.tensor([[-1.,-2.,-3.],[-4.,-5.,-6.]],requires_grad=True)
    kl=torch.tensor([.2,.4],requires_grad=True)
    eta=torch.tensor(.4,requires_grad=True)
    alpha=torch.tensor(1.,requires_grad=True)
    policy,edual,measured,w=s_mpo_objectives(q,lp,eta,kl,alpha)
    assert w.shape==(2,3) and torch.allclose(w.sum(1),torch.ones(2))
    policy.backward(retain_graph=True)
    assert lp.grad is not None and torch.isfinite(lp.grad).all()
    assert q.grad is None and eta.grad is None and alpha.grad is None
    assert kl.grad is not None  # KL gradient flows through CURRENT policy in production
    edual.backward()
    assert eta.grad is not None and q.grad is None
    assert measured.item()==pytest.approx(.3)


def test_exact_masked_KL_and_gradient():
    old=torch.tensor([[0.,1.,90.],[0.,0.,-90.]])
    new=torch.tensor([[.5,0.,-45.],[0.,3.,30.]],requires_grad=True)
    mask=torch.tensor([[True,True,False],[True,True,False]])
    kl=exact_masked_categorical_kl(old,new,mask)
    assert kl.shape==(2,) and (kl>=-1e-7).all()
    kl.sum().backward()
    assert new.grad is not None and new.grad[:,2].abs().sum()==0
    assert exact_masked_categorical_kl(old,old,mask).abs().max()<1e-6


def test_W_V_MPO_elite_gradient_and_bounds():
    logp=torch.tensor([-1.,-2.,-3.,-4.],requires_grad=True)
    adv=torch.tensor([-5.,1.,2.,-2.],requires_grad=True)
    kl=torch.tensor([.02,.01,.03,.02],requires_grad=True)
    eta=torch.tensor(.5,requires_grad=True)
    alpha=torch.tensor(.8,requires_grad=True)
    policy,dual,k,chosen,w=w_vmpo_objectives(logp,adv,eta,kl,alpha)
    assert set(chosen.tolist())=={1,2} and w.sum().item()==pytest.approx(1.)
    policy.backward(retain_graph=True)
    assert logp.grad[0]==0 and logp.grad[3]==0
    assert logp.grad[1]<0 and logp.grad[2]<0
    assert adv.grad is None and eta.grad is None and alpha.grad is None
    dual.backward()
    assert eta.grad is not None


def test_X_component_masks_and_ppo_sign():
    # Component 0 is genuine, 1 is forced bundle-SKIP and 2 is active residual.
    new=torch.zeros(2,1,16,requires_grad=True)
    old=torch.zeros_like(new).detach()
    a=torch.zeros_like(new).detach();a[0,0,0]=2.;a[0,0,2]=-3.
    g=torch.zeros_like(new,dtype=torch.bool);g[0,0,0]=True;g[0,0,2]=True
    loss=x_component_ppo_loss(new,old,a,g,physical_ttis=2)
    loss.backward()
    assert new.grad[0,0,0].item()==pytest.approx(-1.)
    assert new.grad[0,0,2].item()==pytest.approx(1.5)
    assert new.grad[:, :,1].abs().sum()==0
    assert new.grad[1].abs().sum()==0
    with pytest.raises(ValueError,match='divisor'):
        x_component_ppo_loss(new.detach(),old,a,g,physical_ttis=3)


def test_T_selector_and_allocator_share_denominator():
    select_new=torch.zeros(2,1,requires_grad=True)
    select_old=torch.zeros(2,1)
    select_adv=torch.tensor([[2.],[-3.]])
    alloc_new=torch.zeros(2,1,8,requires_grad=True)
    alloc_old=torch.zeros(2,1,8)
    alloc_adv=torch.zeros(2,1,8);alloc_adv[0,0,0]=4.;alloc_adv[1,0,3]=-2.
    genuine=torch.zeros(2,1,8,dtype=torch.bool);genuine[0,0,0]=True;genuine[1,0,3]=True
    loss=t_hierarchical_ppo_loss(select_new,select_old,select_adv,
        alloc_new,alloc_old,alloc_adv,genuine,physical_ttis=2)
    loss.backward()
    assert torch.allclose(select_new.grad,torch.tensor([[-1.],[1.5]]))
    assert alloc_new.grad[0,0,0].item()==pytest.approx(-2.)
    assert alloc_new.grad[1,0,3].item()==pytest.approx(1.)
    assert alloc_new.grad[0,0,1]==0


def test_T_exact_subset_ratio_and_entropy_gradient():
    logits=torch.tensor([.3,-.4,1.0,.5],requires_grad=True)
    old=logits.detach().clone()
    legal=torch.tensor([True,True,True,False])
    chosen=torch.tensor([True,False,True,False])
    trace=subset_sample(logits,legal,2,chosen=chosen)
    old_trace=subset_sample(old,legal,2,chosen=chosen)
    assert torch.allclose(trace.logp-old_trace.logp,torch.zeros(()))
    kl=subset_kl(old,logits,legal,2)
    assert kl.abs()<1e-6
    loss=-trace.logp-.001*subset_entropy(logits,legal,2)
    loss.backward()
    assert logits.grad is not None and logits.grad[3]==0
    assert logits.grad[:3].abs().sum()>0


def test_P_expert_independent_label_gradient_and_value():
    lp=torch.tensor([[-3.,-1.,-2.],[-2.,-2.,-1.]],requires_grad=True)
    ret=torch.tensor([[[1.,3.],[8.,9.],[1.,2.]],[[7.,6.],[5.,6.],[0.,0.]]],requires_grad=True)
    loss,w=p_expert_iteration_batch_loss(lp,ret)
    assert w.shape==(2,3) and torch.allclose(w.sum(-1),torch.ones(2))
    assert w[0,1]>w[0,0]
    loss.backward()
    assert ret.grad is None and lp.grad is not None
    live=torch.randn(3,21,44,requires_grad=True)
    target=torch.randn(3,21,44,requires_grad=True)
    l=p_observation_only_value_loss(live,target);l.backward()
    assert live.grad is not None and target.grad is None


def test_no_singleton_s_mpo_or_w_vmpo():
    with pytest.raises(ValueError):
        s_mpo_objectives(torch.ones(2,1,2),torch.ones(2,1),torch.tensor(1.),torch.zeros(2),torch.tensor(1.))
    with pytest.raises(ValueError):
        w_vmpo_objectives(torch.ones(1),torch.ones(1),torch.tensor(1.),torch.ones(1),torch.tensor(1.))


def test_W_no_signal_skips_update():
    with pytest.raises(ValueError,match='no return contrast'):
        w_vmpo_objectives(torch.ones(4),torch.ones(4),torch.tensor(1.),torch.zeros(4),torch.tensor(1.))


def test_actor_replayed_trace_gradient_updates_S_W_P():
    from test_phase6_r_actor import fullpool
    from oran_scheduler.rl.phase6_r_actor import from_phase4
    from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
    from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
    from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
    obs=from_phase4(fullpool(available=3),(0,2,5))
    torch.manual_seed(1234)
    for constructor in (SConditionalActor,WWholeGroupActor,PCausalStudent):
        actor=constructor().train()
        opt=torch.optim.Adam(actor.parameters(),lr=1e-4)
        with torch.no_grad():
            tr=actor(obs,greedy=False)
        opt.zero_grad(set_to_none=True)
        if constructor is WWholeGroupActor:
            replay=actor(obs,groups=tr.actions)
        else:
            replay=actor(obs,actions=tr.actions)
        assert torch.allclose(tr.logp,replay.logp,atol=1e-5)
        before={n:p.detach().clone() for n,p in actor.named_parameters()}
        (-replay.logp).backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in actor.parameters())
        torch.nn.utils.clip_grad_norm_(actor.parameters(),.5)
        opt.step()
        assert any(not torch.equal(before[n],p) for n,p in actor.named_parameters())


def test_actor_replayed_trace_gradient_updates_X_T():
    from test_phase6_r_actor import fullpool
    from oran_scheduler.rl.phase6_r_actor import from_phase4
    from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor,XPublicAux
    from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
    full=fullpool(available=3,valid=(0,2,5),eligible=(0,2,5))
    obs=from_phase4(full,(0,2,5))
    raw=torch.zeros(10,4);raw[obs.ue_valid&obs.eligible,0]=64.
    nominal=torch.zeros(10,18);nominal[obs.ue_valid&obs.eligible,:3]=40.
    aux=XPublicAux(raw,nominal,'published:smoke')
    x=XCompletionBundleActor()
    opt=torch.optim.Adam(x.parameters(),lr=1e-4)
    with torch.no_grad():tr=x(obs,aux,greedy=False)
    replay=x(obs,aux,goal_actions=tr.goal_actions,bundle_actions=tr.bundle_actions,residual_actions=tr.actions)
    assert torch.allclose(tr.logp,replay.logp,atol=1e-5)
    opt.zero_grad(set_to_none=True);(-replay.logp).backward();opt.step()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in x.parameters())
    t=TTwoLevelPrototype()
    with torch.no_grad():tr=t(full,greedy=False)
    replay=t(full,subset=tr.subset.chosen,allocation_actions=tr.allocation_trace.actions)
    assert torch.allclose(tr.logp,replay.logp,atol=1e-5)
    opt=torch.optim.Adam(t.parameters(),lr=1e-4)
    opt.zero_grad(set_to_none=True);(-replay.logp).backward();opt.step()
    # k=n, so all 3 UE are deterministically shortlisted and selector has zero
    # gradient here. The downstream allocator STILL must update.
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in t.allocator.parameters())
