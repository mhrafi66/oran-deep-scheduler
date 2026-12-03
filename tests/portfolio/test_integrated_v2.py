"""Adversarial Torch gates for the integrated v2 path (must run on CHPC).

These are structural/numerical regressions, not reinforcement-learning
performance evidence. No xfail converts missing runtime into acceptance.
"""
from dataclasses import replace
import copy
import itertools
import math
import torch
import pytest
from test_physical_bridge import context,fake_freezer
from test_physical_trajectory import snapshot
from test_w_value_critic import public_world
from oran_scheduler.rl.portfolio.network_models import (
    capture_public_frame,FullPoolNetworkValue,JointAllocationQ,ConstructionPrefix)
from oran_scheduler.rl.portfolio.prefix_training import ordered_prefixes
from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTTIRecord
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype,subset_logz,subset_entropy
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.learning_core import s_mpo_objectives
from oran_scheduler.rl.portfolio.checkpoint_v2 import pack,unpack
from oran_scheduler.rl.portfolio.s_training import WorldReplayEntry
from oran_scheduler.rl.portfolio.p_training import expert_iteration_objective


def permute_full(full,perm):
    names=('ue','packet','packet_valid','history','history_valid','edge','edge_valid','ue_valid','eligible')
    changes={n:getattr(full,n).index_select(0,perm) for n in names}
    changes['pair']=full.pair.index_select(1,perm).index_select(2,perm)
    return replace(full,**changes)


def test_new_value_outputs_are_equivariant_in_all_40_ues():
    torch.manual_seed(814)
    frame=capture_public_frame(public_world(2,second_ue=True))
    critic=FullPoolNetworkValue().eval()
    perm=torch.randperm(40)
    changed=replace(frame,cells=tuple(permute_full(c,perm) for c in frame.cells))
    with torch.no_grad():a=critic(frame);b=critic(changed)
    torch.testing.assert_close(b[:,0],a[:,0],atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(b[:,1:41],a[:,1:41][:,perm],atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(b[:,41:],a[:,41:],atol=2e-5,rtol=2e-5)


def test_q_distinguishes_complete_allocations_with_same_marginals():
    torch.manual_seed(819)
    frame=capture_public_frame(public_world(2,second_ue=True))
    cells=[]
    for c in frame.cells:
        rbg=c.rbg.clone();rbg[:,1]=torch.arange(18)/18
        edge=c.edge.clone();edge[0,0,0]=.9;edge[19,1,0]=.1
        cells.append(replace(c,rbg=rbg,edge=edge))
    frame=replace(frame,cells=tuple(cells))
    a=torch.zeros(21,18,40,dtype=torch.bool);b=a.clone()
    a[0,0,0]=True;a[0,1,19]=True;b[0,0,19]=True;b[0,1,0]=True
    assert torch.equal(a.sum(1),b.sum(1)) and torch.equal(a.sum(2),b.sum(2))
    q=JointAllocationQ().eval();duals=torch.full((21,43),.1)
    with torch.no_grad():qa=q(frame,a,duals);qb=q(frame,b,duals)
    assert abs(float(qa-qb))>1e-9


def test_t_uses_one_fullpool_encoder_pass():
    actor=TTwoLevelPrototype();full=context(available=3)['state'].tensors
    calls=[]
    hook=actor.selector.encoder.register_forward_hook(lambda *args:calls.append(1))
    actor(full,greedy=False)
    hook.remove()
    assert len(calls)==1 and not hasattr(actor.allocator,'encoder')


def test_w_prior_is_uniform_over_cardinalities_and_keeps_empty(fake_freezer):
    snap,_,_=snapshot('W');obs=snap.observation
    actor=WWholeGroupActor();legal=actor.valid_groups(obs)[0]
    prior=actor.cardinality_prior(obs)[0].masked_fill(~legal,-torch.inf)
    probabilities=prior.softmax(0);sizes=actor.catalogue.sum(-1)
    n=int((obs.ue_valid&obs.eligible).sum())
    masses=torch.stack([probabilities[sizes==k].sum() for k in range(n+1)])
    torch.testing.assert_close(masses,torch.full_like(masses,1/(n+1)))
    assert legal[0] and probabilities[0]>0
    actor.set_collection_step(100000)
    assert torch.equal(actor.cardinality_prior(obs),torch.zeros(1,1013))


def test_x_prefix_cannot_see_current_or_later_goal(fake_freezer):
    snap,_,_=snapshot('X')
    record=PortfolioPhysicalTTIRecord(2,torch.zeros(21,44),{6:snap},False)
    original=list(ordered_prefixes(record))
    assert original
    first=original[0]
    assert first.component==0 and not bool(first.prefix.targeted.any())
    assert not bool(first.prefix.incidence.any())
    for e in original:
        assert not bool(e.prefix.incidence[7:].any())


def test_exact_subset_entropy_against_exhaustive_distribution():
    logits=torch.tensor([-.3,.2,1.1,.6],dtype=torch.float64,requires_grad=True)
    eligible=torch.ones(4,dtype=torch.bool)
    combos=list(itertools.combinations(range(4),2))
    joint=torch.stack([logits[list(c)].sum() for c in combos])
    z=joint.logsumexp(0);p=(joint-z).exp()
    torch.testing.assert_close(subset_logz(logits,eligible,2),z)
    torch.testing.assert_close(subset_entropy(logits,eligible,2),-(p*(joint-z)).sum())
    actual=torch.autograd.grad(subset_entropy(logits,eligible,2),logits,retain_graph=True)[0]
    oracle=torch.autograd.grad(-(p*(joint-z)).sum(),logits)[0]
    torch.testing.assert_close(actual,oracle)


@pytest.mark.parametrize('e,k',[(0.,.02),(.1,0.),(.1,-.02),(float('nan'),.02)])
def test_mpo_rejects_invalid_budgets(e,k):
    with pytest.raises(ValueError):
        s_mpo_objectives(torch.zeros(2,4,2),torch.zeros(2,4),torch.tensor(1.),
                         torch.zeros(2),torch.tensor(1.),e_budget=e,kl_budget=k)


def test_safe_replay_checkpoint_roundtrip(tmp_path):
    frame=capture_public_frame(public_world(2))
    entry=WorldReplayEntry(frame,None,{0:(0,2,5)},{},torch.zeros(21,18,40,dtype=torch.bool),
                          torch.zeros(21,44),True,1)
    path=tmp_path/'test.pt';torch.save(pack({'entry':entry}),path)
    restored=unpack(torch.load(path,weights_only=True))['entry']
    assert restored.terminal and restored.shortlists==entry.shortlists
    torch.testing.assert_close(restored.frame.cells[0].ue,entry.frame.cells[0].ue)


def test_p_uses_clipped_baseline_relative_weights_and_kl():
    logp=torch.zeros(1,8,requires_grad=True)
    scores=torch.arange(8).double()[None,:,None].expand(1,8,8)*10
    kl=torch.tensor([.03],requires_grad=True)
    loss,weights,fraction=expert_iteration_objective(logp,scores,torch.tensor([30.]),kl,alpha=2.)
    loss.backward()
    assert fraction>0 and torch.allclose(kl.grad,torch.tensor([2.]))
    assert torch.equal(weights[0,4:],weights[0,4].expand(4))
    torch.testing.assert_close(logp.grad,-weights.float())


def test_t_stochastic_selector_has_nonzero_score_gradient_above_ten_ues():
    from test_phase6_r_actor import fullpool
    torch.manual_seed(835)
    full=fullpool(available=3,valid=tuple(range(12)),eligible=tuple(range(12)))
    actor=TTwoLevelPrototype()
    trace=actor(full,greedy=False)
    assert trace.subset.k==10 and len(trace.selected_ids)==10
    assert float(trace.subset.logp)<0
    (-trace.subset.logp).backward()
    gradients=[p.grad for p in actor.selector.score.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients)>0
    # This synthetic structural check does not satisfy the physical T gate.
