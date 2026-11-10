"""W v0.8: full-40-UE/21-cell causal critic and real component target tests.

These are CPU contracts, not a claim of physical GPU performance.
"""
from dataclasses import replace
import copy

import pytest
import torch

from test_physical_bridge import context, fake_freezer
from test_w_physical_vmpo import recorded_w_cohort
from oran_scheduler.rl.portfolio.physical_returns import (
    completed_cohort_targets, physical_boundary_gae,
)
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_physical_vmpo import make_w_physical_actor_batch
from oran_scheduler.rl.portfolio.w_value_critic import (
    WCausalValueFrame, WFullPoolNetworkValue,
    capture_w_causal_value_frame,stack_w_causal_value_frames,
    train_w_causal_value_once,
)


def public_world(t=0, *, second_ue=False):
    basic=context(available=3)['state']
    tensors=basic.tensors
    if second_ue:
        valid=tensors.ue_valid.clone()
        valid[19]=True  # A full-pool user OUTSIDE the actor's short PF slice
        ue=tensors.ue.clone()
        ue[19,0]=.75
        tensors=replace(tensors,ue_valid=valid,ue=ue)
    tensors=replace(tensors,tti_index=t)
    state=replace(basic,tti_index=t,tensors=tensors)
    return {cid:copy.deepcopy(state) for cid in range(21)}


def test_causal_fullpool_predecision_features_are_independent_and_complete():
    states=public_world(0,second_ue=True)
    f=capture_w_causal_value_frame(states)
    f.validate()
    assert f.ue_features.shape==(21,40,49)
    assert f.ue_valid.shape==(21,40)
    assert f.ue_valid[:,19].all()  # not erased by fixed TDS candidate shortlist
    assert f.ue_features[0,19,0].item()==pytest.approx(.75)
    states[0].tensors.ue[19,0]=0.12345
    assert f.ue_features[0,19,0].item()==pytest.approx(.75)
    with pytest.raises(ValueError,match='21'):
        capture_w_causal_value_frame({0:states[0]})
    with pytest.raises(ValueError,match='clocks'):
        bad=public_world(0)
        bad[3]=replace(bad[3],tti_index=1)
        capture_w_causal_value_frame(bad)


def test_w_network_value_outputs_all_cells_and_all_44_components():
    f0=capture_w_causal_value_frame(public_world(0))
    f1=capture_w_causal_value_frame(public_world(1))
    batch=stack_w_causal_value_frames([f0,f1])
    critic=WFullPoolNetworkValue()
    output=critic(batch)
    assert output.shape==(2,21,44)
    assert torch.equal(output,torch.zeros_like(output))  # cold-start only
    with pytest.raises(ValueError,match='Missing/duplicate'):
        stack_w_causal_value_frames([f0,f0])
    # Cross-cell predictions depend on the entire public 21-cell state after
    # learning, not only on a cell's local candidate shortlist.
    with torch.no_grad():
        critic.value_head.weight.fill_(.005)
        critic.value_head.bias.fill_(0.)
    changed=copy.deepcopy(batch)
    changed.ue_features[0,17,0,0]+=0.5
    out2=critic(changed)
    assert bool(torch.isfinite(out2).all())
    assert not torch.allclose(output,out2)


def test_w_value_supervision_from_delayed_ack_and_cost_gae(fake_freezer):
    model=WWholeGroupActor()
    traj=recorded_w_cohort(model)
    frames=stack_w_causal_value_frames([
        capture_w_causal_value_frame(public_world(t)) for t in range(6)
    ])
    critic=WFullPoolNetworkValue()
    with torch.no_grad():
        before=critic(frames).detach().double()
    snapshot=torch.cat((before,torch.zeros(1,21,44,dtype=torch.float64)),0)
    duals=torch.zeros(21,43,dtype=torch.float64)
    duals[2,0]=1.
    targets=completed_cohort_targets(traj,duals)
    gae=physical_boundary_gae(targets,snapshot,trace_lambda=.95)
    assert gae.component_value_targets.shape==(6,21,44)
    assert gae.component_value_targets[1,2,1].item()==pytest.approx(.5)
    assert gae.component_value_targets[4,6,0].item()==pytest.approx(8.)
    wb=make_w_physical_actor_batch(traj,duals,frozen_predecision_values=snapshot)
    assert wb.baseline=='frozen-predecision-44-component-values'
    critic_opt=torch.optim.Adam(critic.parameters(),lr=2e-4)
    metrics=train_w_causal_value_once(critic=critic,optimizer=critic_opt,
        frames=frames,component_value_targets=gae.component_value_targets)
    assert metrics.gradient_norm>0
    assert metrics.changed_parameter_tensors>0
    assert metrics.causal_world_ttis==6
    assert metrics.outputs_per_cell==44
    assert metrics.num_cells==21
    assert metrics.loss_before>0
    assert metrics.loss_after>=0
    with torch.no_grad():
        after=critic(frames).detach().double()
    assert bool((after-before).abs().sum()>0)
    # The frozen snapshot is unchanged: no critic hindsight can retroactively
    # rewrite the sampled actor's original physical-time advantage labels.
    assert torch.equal(snapshot[:-1],before)
    with pytest.raises(ValueError,match='component targets'):
        train_w_causal_value_once(critic=critic,optimizer=critic_opt,
            frames=frames,component_value_targets=torch.zeros(6,21,43))


def test_W_value_capture_is_opt_in_for_real_world_runner():
    from run_phase4_portfolio_world_smoke import evaluate_portfolio
    import inspect
    sig=inspect.signature(evaluate_portfolio)
    assert sig.parameters['capture_w_value_frames'].default is False
