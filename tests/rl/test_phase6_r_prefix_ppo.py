"""Slice 4 numerical PPO tests: synthetic causal fixtures, no Sionna learning claims."""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from oran_scheduler.rl.phase6_r_prefix_ppo import (
    NUM_CELLS, COSTS, COMPONENTS, STAGES, STATES,
    RFrozenMultipliers, RActorWorldSample, physical_time_gae,
    network_stage_advantages, prefix_ppo_loss, component_value_loss,
    sample_local_world, replay_local_world, build_joint_prefix,
)
from tests.rl.test_phase6_r_actor import fullpool
from tests.rl.test_phase6_r_network_critic import fixture


def blank(t=1, *, value=0., dtype=torch.float64):
    return torch.full((t, STATES, NUM_CELLS, COMPONENTS),value,dtype=dtype)


def feedback(t=1, dtype=torch.float64):
    return torch.zeros(t,NUM_CELLS,COMPONENTS,dtype=dtype)


def test_physical_gae_two_world_ttis_and_internal_zero_time():
    v=blank(2)
    events=feedback(2)
    events[0,0,0]=1.
    events[1,0,0]=2.
    out=physical_time_gae(frozen_prefix_values=v,physical_feedback=events,
        bootstrap=None,terminal=True,physical_lambda=.95)
    assert out.advantages.shape==(2,STATES,NUM_CELLS,COMPONENTS)
    assert out.advantages[0,:,0,0].tolist()==pytest.approx([2.9]*STATES)
    assert out.advantages[1,:,0,0].tolist()==pytest.approx([2.]*STATES)
    assert out.advantages[0,0,1:].count_nonzero()==0
    assert torch.equal(out.returns,out.advantages)
    assert not out.advantages.requires_grad


def test_gae_physical_lambda_zero_changes_only_physical_boundary():
    v=blank(2)
    events=feedback(2)
    events[0,:,0]=1.
    events[1,:,0]=2.
    out=physical_time_gae(frozen_prefix_values=v,physical_feedback=events,
        bootstrap=None,terminal=True,physical_lambda=0.)
    assert torch.allclose(out.advantages[0,:,0,0],torch.ones(STATES,dtype=v.dtype))
    assert torch.allclose(out.advantages[1,:,0,0],torch.full((STATES,),2.,dtype=v.dtype))


def test_gae_rollout_truncation_uses_bootstrap_not_terminal():
    v=blank()
    e=feedback()
    e[0,0,0]=.5
    b=torch.zeros(NUM_CELLS,COMPONENTS,dtype=v.dtype)
    b[0,0]=3.
    with pytest.raises(ValueError,match='Truncated rollout'):
        physical_time_gae(frozen_prefix_values=v,physical_feedback=e,
            bootstrap=None,terminal=False)
    truncated=physical_time_gae(frozen_prefix_values=v,physical_feedback=e,
            bootstrap=b,terminal=False)
    terminal=physical_time_gae(frozen_prefix_values=v,physical_feedback=e,
            bootstrap=b,terminal=True)
    assert truncated.advantages[0,8,0,0].item()==pytest.approx(3.5)
    assert terminal.advantages[0,8,0,0].item()==pytest.approx(.5)
    assert truncated.advantages[0,0,0,0].item()==pytest.approx(3.5)


def test_gae_frozen_value_targets_and_potential_shaping():
    v=blank(value=2.)
    v.requires_grad_(True)
    e=feedback()
    e[0,0,0]=1.
    out=physical_time_gae(frozen_prefix_values=v,physical_feedback=e,bootstrap=None,terminal=True)
    assert not out.advantages.requires_grad
    assert not out.returns.requires_grad
    assert out.advantages[0,7,0,0].item()==pytest.approx(-1.)
    assert out.advantages[0,8,0,0].item()==pytest.approx(-1.)
    assert out.returns[0,0,0,0].item()==pytest.approx(1.)


def test_gae_rejects_truncated_steps_bad_shapes_and_dtype():
    v=blank()
    e=feedback()
    for bad in (torch.zeros(0,21,44),torch.zeros(1,20,44),torch.full((1,21,44),float('nan'))):
        with pytest.raises((ValueError,TypeError)):
            physical_time_gae(frozen_prefix_values=v,physical_feedback=bad,
                bootstrap=None,terminal=True)
    with pytest.raises(ValueError,match='device/dtype'):
        physical_time_gae(frozen_prefix_values=v,physical_feedback=e.float(),bootstrap=None,terminal=True)
    with pytest.raises(ValueError,match='between'):
        physical_time_gae(frozen_prefix_values=v,physical_feedback=e,
            bootstrap=None,terminal=True,physical_lambda=1.2)


def test_exact_21_cell_43_constraint_scalarization_and_frozen_multipliers():
    v=blank(2)
    e=feedback(2)
    # One reward only, an independent unfair UE cost, and one class cost.
    e[0,0,0]=21.
    e[0,0,1]=2.
    e[0,4,43]=3.
    targ=physical_time_gae(frozen_prefix_values=v,physical_feedback=e,
        bootstrap=None,terminal=True,physical_lambda=0.)
    dual=torch.zeros(NUM_CELLS,COSTS,dtype=v.dtype)
    dual[0,0]=2.
    dual[4,42]=4.
    snap=RFrozenMultipliers.snapshot(dual)
    dual.add_(100.)
    assert snap.weights[0,0]==2 and snap.weights[4,42]==4
    a=network_stage_advantages(targ,snap,normalize=False)
    assert a.shape==(2,8)
    assert a[0,0].item()==pytest.approx((21-4-12)/21)
    assert a[1,0]==0.
    assert not a.requires_grad
    assert not torch.equal(snap.weights,dual)


def test_scalarization_one_batch_scale_after_costs_not_per_component():
    v=blank(2)
    e=feedback(2)
    e[0,:,0]=.5
    e[1,:,0]=2.
    t=physical_time_gae(frozen_prefix_values=v,physical_feedback=e,
        bootstrap=None,terminal=True,physical_lambda=0.)
    m=RFrozenMultipliers.snapshot(torch.zeros(21,43,dtype=v.dtype))
    raw=network_stage_advantages(t,m,normalize=False)
    scaled=network_stage_advantages(t,m,normalize=True)
    assert scaled[0,0]/raw[0,0]==pytest.approx(1./float(raw.std(unbiased=False)))
    assert scaled[1,0]/raw[1,0]==pytest.approx(1./float(raw.std(unbiased=False)))
    with pytest.raises(ValueError,match='nonnegative'):
        RFrozenMultipliers.snapshot(-torch.ones_like(m.weights))



def test_gae_matches_existing_round3_vector_reference():
    from oran_scheduler.rl.phase4_trace import Phase4TraceRow, compute_phase4_gae
    torch.manual_seed(77)
    values=torch.randn(2,9,21,44,dtype=torch.float64) * .02
    events=torch.randn(2,21,44,dtype=torch.float64) * .01
    bootstrap=torch.randn(21,44,dtype=torch.float64) * .02
    for terminal in (False,True):
        target=physical_time_gae(frozen_prefix_values=values,physical_feedback=events,
                                 bootstrap=bootstrap,terminal=terminal,physical_lambda=.95)
        for c in (0,5,20):
            old=torch.cat((values[:,:,c,:].reshape(18,44),bootstrap[c][None,:]),dim=0)
            rows=[]
            for t in range(2):
                rows += [Phase4TraceRow(physical_boundary=False) for _ in range(8)]
                rows += [Phase4TraceRow(physical_boundary=True,
                    terminated=(terminal and t==1),
                    reward_and_costs=tuple(events[t,c].tolist()))]
            ref_a,ref_t=compute_phase4_gae(rows=tuple(rows),values=old,physical_lambda=.95)
            assert torch.allclose(target.advantages[:,:,c,:].reshape(18,44),ref_a,atol=1e-11)
            assert torch.allclose(target.returns[:,:,c,:].reshape(18,44),ref_t,atol=1e-11)

def ppo_inputs(a=1.,b=0.,old=0.,entropy=0.,mask=True,dtype=torch.float32):
    current=torch.full((1,8,21),float(a),dtype=dtype,requires_grad=True)
    before=torch.full((1,8,21),float(old),dtype=dtype)
    ent=torch.full((1,8,21),float(entropy),dtype=dtype,requires_grad=True)
    genuine=torch.zeros(1,8,21,dtype=torch.bool)
    genuine[0,0,0]=mask
    advantage=torch.full((1,8),float(b),dtype=dtype)
    return current,before,ent,genuine,advantage


def test_ppo_clips_complete_cell_stage_product_not_branches():
    # New joint stage probability is x1.20, not 18 independent x1.20 ratios.
    c,o,h,g,a=ppo_inputs(a=float(torch.log(torch.tensor(1.2))),b=1.)
    out=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                        scalar_advantage=a,entropy_coefficient=0.)
    assert out.policy_loss.item()==pytest.approx(-1.1,abs=1e-6)
    assert out.clipped_fraction.item()==pytest.approx(1.)
    assert out.policy_loss.requires_grad  # policy loss has graph
    out.policy_loss.backward()
    assert torch.isfinite(c.grad).all()
    # Clipped favorable update has zero gradient from that saturated sample.
    assert c.grad.abs().sum().item()==pytest.approx(0.)
    c,o,h,g,a=ppo_inputs(a=float(torch.log(torch.tensor(1.2))),b=-1.)
    negative=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                             scalar_advantage=a,entropy_coefficient=0.)
    assert negative.policy_loss.item()==pytest.approx(1.2,abs=1e-6)


def test_ppo_exact_denominator_world_ttis_not_number_of_stages_or_cells():
    c,o,h,g,a=ppo_inputs(a=0.,b=2.,entropy=1.)
    result=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                            scalar_advantage=a,entropy_coefficient=.001)
    assert result.policy_loss.item()==pytest.approx(-2.)
    assert result.entropy_bonus.item()==pytest.approx(.001)
    assert result.approx_kl_per_cell.item()==pytest.approx(0.)
    assert not result.early_stop
    # Adding deterministic stages/cells does not dilute the one sampled action.
    g[0,1:,:]=False
    c.data[0,1:,:]=10.
    result2=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                             scalar_advantage=a,entropy_coefficient=0.)
    assert result2.policy_loss.item()==pytest.approx(-2.)


def test_ppo_kl_early_stop_and_exact_deterministic_padding_exclusion():
    c,o,h,g,a=ppo_inputs(a=2.,b=1.)
    result=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                            scalar_advantage=a,entropy_coefficient=0.,kl_limit_per_cell=.01)
    assert result.early_stop
    assert result.approx_kl_per_cell.item()>0
    g.fill_(False)
    # No genuine choice means zero actor loss despite nonzero stored logp.
    neutral=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                            scalar_advantage=a,entropy_coefficient=0.)
    assert neutral.policy_loss.item()==0
    assert neutral.approx_kl_per_cell.item()==0


def test_ppo_old_likelihood_and_advantage_have_no_grad():
    c,o,h,g,a=ppo_inputs(a=.01,b=.25,entropy=.3)
    o.requires_grad_()
    a.requires_grad_()
    out=prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,
                        scalar_advantage=a)
    (out.policy_loss-out.entropy_bonus).backward()
    assert c.grad is not None and c.grad.abs().sum()>0
    assert h.grad is not None and h.grad.abs().sum()>0
    assert o.grad is None and a.grad is None


def test_ppo_rejects_drift_mismatched_shapes_and_bad_entropy():
    c,o,h,g,a=ppo_inputs()
    c.data.fill_(35.)
    with pytest.raises(ValueError,match='drift'):
        prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,scalar_advantage=a)
    c.data.zero_()
    h.data.fill_(-1.)
    with pytest.raises(ValueError,match='nonnegative'):
        prefix_ppo_loss(current_logp=c,old_logp=o,entropy=h,genuine=g,scalar_advantage=a)
    h.data.zero_()
    with pytest.raises(ValueError,match='shape'):
        prefix_ppo_loss(current_logp=c,old_logp=o[:,:,:20],entropy=h,genuine=g,scalar_advantage=a)


def test_component_critic_loss_padded_ue_cost_no_gradient_and_fixed_44():
    p=torch.zeros(1,9,21,44,requires_grad=True)
    q=torch.ones_like(p,requires_grad=True)
    mask=torch.ones_like(p,dtype=torch.bool)
    mask[:,:,:,2]=False
    q.data[:,:,:,2]=1000.
    loss=component_value_loss(current_values=p,frozen_targets=q,valid=mask)
    assert loss.item()==pytest.approx(43./44.)
    loss.backward()
    assert q.grad is None
    assert p.grad is not None
    assert p.grad[:,:,:,2].abs().sum().item()==0.


def example_world(device='cpu'):
    # Requires complete full-pool causal reports, not a real radio provider.
    base=fixture(stage=0,device=device)
    fulls=tuple(x.full for x in base.cells)
    actor_obs=tuple(from_phase4(full,(0,2,33)) for full in fulls)
    return base,fulls,actor_obs


def test_local_actor_replay_and_prefix_stage_before_action():
    torch.manual_seed(31)
    base,fulls,observations=example_world()
    actor=RRelationalActor().eval()
    sample=sample_local_world(actor,observations,greedy=True)
    assert sample.actions.shape==(21,8,18)
    assert sample.old_stage_logp.shape==(8,21)
    assert sample.genuine.shape==(8,21)
    start=build_joint_prefix(full_cells=fulls,observations=observations,
                             sample=sample,stage=0,links=base.links)
    assert not start.cells[0].incidence.any()
    end=build_joint_prefix(full_cells=fulls,observations=observations,
                             sample=sample,stage=8,links=base.links)
    assert end.cells[0].incidence.sum() <= 8*18
    replay=replay_local_world(actor,observations,sample)
    assert replay.stage_logp.shape==(8,21)
    assert replay.entropy.shape==(8,21)
    assert torch.allclose(replay.stage_logp,sample.old_stage_logp,atol=2e-5)
    assert torch.equal(replay.genuine,sample.genuine)
    assert replay.stage_logp.requires_grad
    # Changed TTI or event identity must not be silently replayed.
    mismatched=list(observations)
    mismatched[7]=replace(observations[7],tti_index=observations[7].tti_index+1)
    with pytest.raises(ValueError,match='different physical TTI'):
        replay_local_world(actor,mismatched,sample)


def test_full_pool_prefix_rejects_invalid_duplicate_and_future():
    base,fulls,observations=example_world()
    actor=RRelationalActor().eval()
    sample=sample_local_world(actor,observations,greedy=True)
    bad=sample.actions.clone()
    bad[0,0,0]=1
    bad[0,1,0]=1
    altered=replace(sample,actions=bad)
    with pytest.raises(ValueError,match='duplicate'):
        build_joint_prefix(full_cells=fulls,observations=observations,
            sample=altered,stage=2,links=base.links)
    future=replace(base.links,report_tti=base.cells[0].full.tti_index+1)
    with pytest.raises(ValueError,match='arrived'):
        build_joint_prefix(full_cells=fulls,observations=observations,
            sample=sample,stage=0,links=future)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_actor_and_critic_numerical_one_step_on_device(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('Requires allocated CUDA GPU')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    base,fulls,observations=example_world(device)
    actor=RRelationalActor().to(device).train()
    value=RNetworkV64().to(device).train()
    original=sample_local_world(actor,observations,greedy=True)
    replay=replay_local_world(actor,observations,original)
    v=blank(dtype=torch.float32).to(device)
    events=feedback(dtype=torch.float32).to(device)
    events[0,0,0]=.001
    events[0,0,1]=.0002
    targets=physical_time_gae(frozen_prefix_values=v,physical_feedback=events,
                              bootstrap=None,terminal=True)
    price=torch.full((21,43),.1,device=device)
    scaled=network_stage_advantages(targets,RFrozenMultipliers.snapshot(price))
    out=prefix_ppo_loss(current_logp=replay.stage_logp[None,:,:],
        old_logp=original.old_stage_logp[None,:,:],entropy=replay.entropy[None,:,:],
        genuine=original.genuine[None,:,:],scalar_advantage=scaled)
    (out.policy_loss-out.entropy_bonus).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in actor.parameters())
    zero=build_joint_prefix(full_cells=fulls,observations=observations,
                            sample=original,stage=0,links=base.links)
    prediction=value(zero)
    tgt=prediction.detach()+.01
    loss=value.masked_mse(prediction,tgt,value.value_mask(zero))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in value.parameters())
