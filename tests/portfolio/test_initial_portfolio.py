"""CPU-only shape, law, and causality-contract tests. NO Sionna claims."""
import itertools
import math
import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor, group_catalogue, vmpo_weights
from oran_scheduler.rl.portfolio.t_subset import (subset_sample,subset_logz,
    subset_marginals,subset_entropy,subset_kl)
from oran_scheduler.rl.portfolio.x_bundles import propose_bundles, XGoalBundleHead
from oran_scheduler.rl.portfolio.p_planning import (CausalBelief,
    teacher_weights,expert_iteration_loss,assert_independent_scenario_seeds)
from oran_scheduler.rl.portfolio.s_mpo import sampled_mpo_weights,mpo_eta_loss

# Keep the test tied to the existing production fixture instead of inventing new tensors.
from test_phase6_r_actor import fullpool

@pytest.fixture
def obs():
    return from_phase4(fullpool(available=3),(0,2,5))


def test_s_exact_likelihood_replay_and_legal_output(obs):
    torch.manual_seed(2)
    model=SConditionalActor().eval()
    with torch.no_grad():
        a=model(obs,greedy=False)
        b=model.rollout(obs,actions=a.actions)
    assert a.actions.shape==(8,2,9)
    assert a.legal_masks.shape==(8,2,9,11)
    assert torch.equal(a.actions,b.actions)
    assert torch.allclose(a.logp,b.logp,atol=1e-5)
    assert torch.equal(a.allocation.candidate_by_user_slot,b.allocation.candidate_by_user_slot)
    assert (a.allocation.candidate_by_user_slot[:,3:]==-1).all()
    bad=a.actions.clone(); bad[0,0,2]=1 # band 4 unavailable
    with pytest.raises(ValueError,match='Illegal'):
        model.rollout(obs,actions=bad)


def test_w_whole_group_catalogue_normalization(obs):
    groups=group_catalogue()
    assert groups.shape==(1013,10)
    assert groups[0].sum()==0
    model=WWholeGroupActor().eval()
    with torch.no_grad():
        legal=model.valid_groups(obs)
        assert legal.shape==(18,1013)
        assert legal[3:,0].all() and not legal[3:,1:].any()
        a=model(obs,greedy=True)
        b=model.rollout(obs,groups=a.actions)
    assert a.actions.shape==(18,)
    assert torch.allclose(a.logp,b.logp,atol=1e-5)
    assert torch.equal(a.allocation.candidate_by_user_slot,b.allocation.candidate_by_user_slot)


def test_t_exact_conditional_bernoulli_law():
    z=torch.tensor([math.log(2.),0.,0.,-8.],requires_grad=True)
    mask=torch.tensor([True,True,True,False])
    k=2
    expected=torch.tensor([.4,.4,.2])
    subsets=[(0,1),(0,2),(1,2)]
    got=[]
    for s in subsets:
        selected=torch.tensor([i in s for i in range(4)])
        got.append(subset_sample(z,mask,k,chosen=selected).logp.exp())
    assert torch.allclose(torch.stack(got),expected,atol=1e-6)
    assert torch.allclose(subset_marginals(z,mask,k),torch.tensor([.8,.6,.6,0.]),atol=1e-5)
    assert torch.allclose(subset_marginals(z,mask,k),torch.autograd.grad(subset_logz(z,mask,k),z)[0],atol=1e-5)
    assert torch.allclose(subset_kl(z,z+.02,mask,k),z.new_zeros(()),atol=1e-5)
    assert subset_entropy(z,mask,k).item()>0
    for seed in range(6):
        out=subset_sample(z.detach(),mask,k,generator=torch.Generator().manual_seed(seed))
        assert out.chosen.sum()==2 and not out.chosen[-1]
    assert subset_sample(z.detach(),mask,k,greedy=True).chosen.tolist()==[True,True,False,False]


def test_x_proposal_bound_and_determinism(obs):
    nominal=torch.arange(18,0,-1).float()
    zero=torch.zeros(18)
    legal=torch.ones(18,dtype=torch.bool)
    a=propose_bundles(nominal=nominal,age=zero,error=zero,overlap=zero,legal=legal,demand=19.)
    b=propose_bundles(nominal=nominal,age=zero,error=zero,overlap=zero,legal=legal,demand=19.)
    assert a==b and 1<=len(a)<=24
    assert all(len(set(p))==len(p) for p in a)
    head=XGoalBundleHead().eval()
    targeted=torch.zeros(10,dtype=torch.bool)
    used=torch.zeros(18,10,dtype=torch.bool)
    with torch.no_grad():
        # Force STOP to check exact log probability and no bundle factor.
        demand=torch.zeros(10,4); demand[0,0]=64.
        nominal=torch.zeros(10,18); nominal[0,:3]=40.
        c=head.single_round(obs,targeted=targeted,used=used,raw_prefix_bytes=demand,
                            nominal_bytes=nominal,goal=torch.tensor(0))
        goal=head.single_round(obs,targeted=targeted,used=used,raw_prefix_bytes=demand,
                               nominal_bytes=nominal,goal=torch.tensor(1),bundle=torch.tensor(1))
    assert goal.bundle is not None and goal.bundle_incidence.any()
    assert c.bundle is None and not c.bundle_incidence.any()


def test_p_rejects_future_information():
    b=CausalBelief(observation_tti=4,public_report_tti=3,
                   particle_states=torch.zeros(128,2),log_weights=torch.zeros(128),source='causal_prior:test')
    assert b.effective_sample_size()==pytest.approx(128.)
    with pytest.raises(ValueError,match='disjoint'):
        assert_independent_scenario_seeds([1,2],[2,3],4)
    logits=torch.tensor([-2.,-1.,-3.],requires_grad=True)
    values=torch.tensor([[3.,4.],[0.,1.],[1.,2.]])
    assert torch.allclose(teacher_weights(values).sum(),torch.ones(()))
    loss=expert_iteration_loss(logits,values)
    loss.backward()
    assert logits.grad is not None


def test_mpo_weights_and_eta_objective():
    q=torch.tensor([[1.,3.,2.],[0.,-2.,4.]])
    w=sampled_mpo_weights(q,eta=.2)
    assert torch.allclose(w.sum(-1),torch.ones(2))
    eta=torch.tensor(1.,requires_grad=True)
    value=mpo_eta_loss(q,eta)
    value.backward()
    assert torch.isfinite(eta.grad)


def test_t_end_to_end_subset_allocator_composition():
    from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
    full=fullpool(available=2,valid=(0,2,5),eligible=(0,2,5))
    model=TTwoLevelPrototype().eval()
    with torch.no_grad():
        output=model(full,greedy=True)
        again=model(full,subset=output.subset.chosen,allocation_actions=output.allocation_trace.actions)
    assert output.selected_ids==(0,2,5)
    assert torch.allclose(output.logp,again.logp,atol=1e-6)
    assert output.allocation_trace.decision.queue_ue_by_candidate==output.selected_ids


def test_w_s_bridge_adapter_refuses_fake_likelihood(obs):
    from oran_scheduler.rl.portfolio.common import bridge_only_rtrace
    model=SConditionalActor().eval()
    with torch.no_grad():
        tr=model(obs,greedy=True)
    bridge=bridge_only_rtrace(tr)
    assert torch.equal(bridge.actions,bridge.allocation.candidate_by_user_slot+1)
    assert torch.isnan(bridge.logp)


def test_t_full_subset_neutral_distribution():
    for n in (1,3,5):
        logits=torch.zeros(n,requires_grad=True)
        elig=torch.ones(n,dtype=torch.bool)
        for k in range(n+1):
            got=[]
            for chosen in itertools.combinations(range(n),k):
                bits=torch.tensor([i in chosen for i in range(n)])
                got.append(subset_sample(logits,elig,k,chosen=bits).logp.exp())
            assert torch.allclose(torch.stack(got).sum(),torch.ones(()),atol=1e-5)
            mu=subset_marginals(logits,elig,k)
            assert mu.sum().item()==pytest.approx(k,abs=1e-5)


def test_s_and_w_logprobability_gradients(obs):
    for actor in (SConditionalActor(),WWholeGroupActor()):
        actor.zero_grad(set_to_none=True)
        actor(obs,greedy=True).logp.backward()
        grads=[p.grad for p in actor.parameters() if p.requires_grad]
        assert any(g is not None and torch.isfinite(g).all() and bool((g!=0).any()) for g in grads)


def test_t_selector_gradient_flows_from_logsubset_probability():
    from oran_scheduler.rl.portfolio.t_subset import TShortlistScores
    model=TShortlistScores()
    full=fullpool(available=3,valid=(0,2,5),eligible=(0,2,5))
    # k=3 with exactly 3 eligible is deterministic: no selector signal.
    # Add fourth eligible UE so that selection has nontrivial support.
    from dataclasses import replace
    full=replace(full,ue_valid=full.ue_valid.clone(),eligible=full.eligible.clone())
    full.ue_valid[6]=True;full.eligible[6]=True
    full.ue[6]=full.ue[0].clone()
    out=model(full)
    # Use k=2 diagnostic law, independent of production k=min(10,n) default.
    chosen=torch.zeros(40,dtype=torch.bool);chosen[[0,2]]=True
    loss=-subset_sample(out,full.eligible,2,chosen=chosen).logp
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.parameters())
