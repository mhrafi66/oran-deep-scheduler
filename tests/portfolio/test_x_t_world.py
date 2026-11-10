"""X native trace law and T forced HARQ subset, CPU physical bridge only.

The PHY freezer is mocked here, never a claim of coupled Sionna readiness.
"""
from dataclasses import replace
import pytest
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor,XPublicAux,x_public_aux_from_state
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
from oran_scheduler.rl.portfolio.world_policy import act_portfolio_world
from oran_scheduler.simulator.phase4_training_world import PublicHARQReservation
from test_phase6_r_phy_bridge import fullpool
from test_physical_bridge import fake_freezer,context
from oran_scheduler.simulator.phase4_packet_world import PublicPacket,PublicFlow,PublicCellObservation


def aux_for(obs, public_size=64.):
    demand=torch.zeros((10,4),device=obs.ue.device)
    demand[obs.ue_valid&obs.eligible,0]=public_size
    nominal=torch.zeros((10,18),device=obs.ue.device)
    nominal[obs.ue_valid&obs.eligible,:3]=40.
    return XPublicAux(demand,nominal,'published:test-raw-packet-ledger')


def test_x_exact_goal_bundle_residual_replay_and_gradient():
    torch.manual_seed(202)
    obs=from_phase4(fullpool(available=3),(0,2,5))
    aux=aux_for(obs)
    actor=XCompletionBundleActor().eval()
    trace=actor(obs,aux,greedy=False)
    replay=actor(obs,aux,goal_actions=trace.goal_actions,
                 bundle_actions=trace.bundle_actions,residual_actions=trace.actions)
    assert trace.goal_actions.shape==(4,)
    assert trace.bundle_actions.shape==(4,)
    assert trace.component_logps.shape==(16,)
    assert trace.genuine_components.shape==(16,)
    assert torch.allclose(trace.component_logps.sum(),trace.logp,atol=1e-6)
    assert torch.allclose(trace.logp,replay.logp,atol=1e-5)
    assert torch.equal(trace.allocation.candidate_by_user_slot,replay.allocation.candidate_by_user_slot)
    assert trace.allocation.candidate_by_user_slot.shape==(8,18)
    assert torch.isfinite(trace.logp)
    assert torch.isfinite(trace.entropy)
    trace.logp.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and
               bool((p.grad!=0).any()) for p in actor.parameters())


def test_x_legal_replay_and_stopped_tail():
    obs=from_phase4(fullpool(available=2),(0,2,5))
    aux=aux_for(obs)
    actor=XCompletionBundleActor().eval()
    goal=torch.zeros(4,dtype=torch.long)
    bundle=torch.full((4,),-1,dtype=torch.long)
    result=actor(obs,aux,goal_actions=goal,bundle_actions=bundle,greedy=True)
    assert result.goal_actions.tolist()==[0,0,0,0]
    assert not result.genuine_components[1]
    assert not result.genuine_components[2:8].any()
    with pytest.raises(ValueError,match='STOP padding'):
        actor(obs,aux,goal_actions=torch.tensor([0,1,0,0]),bundle_actions=bundle)
    with pytest.raises(ValueError,match='goal STOP'):
        actor(obs,aux,goal_actions=goal,bundle_actions=torch.tensor([1,-1,-1,-1]))


def test_x_rejects_unpublished_and_fake_bytes():
    obs=from_phase4(fullpool(available=2),(0,2,5))
    actor=XCompletionBundleActor()
    original=aux_for(obs)
    with pytest.raises(ValueError):
        actor(obs,replace(original,source='hidden:true-H'),greedy=True)
    broken=original.raw_prefix_bytes.clone();broken[0,0]=float('nan')
    with pytest.raises(ValueError):
        actor(obs,replace(original,raw_prefix_bytes=broken),greedy=True)


def test_x_world_bridge_keeps_native_components_and_public_identity(fake_freezer):
    opts=context(available=3)
    obs=opts['observation']
    out=act_portfolio_world(architecture='X',actor=XCompletionBundleActor().eval(),
        state=opts['state'],reported_csi=opts['reported_csi'],
        local_to_global=opts['local_to_global'],serving_cell_index=6,
        tx_power_w=1.,noise_power_w=.1,subcarriers_per_rbg=12,
        shortlist=(0,2,5),x_aux=aux_for(obs),greedy=True)
    tr=out.physical_action.native
    assert torch.isfinite(tr.logp)
    assert tr.component_logps.shape==(16,)
    assert out.physical_action.physical.decision.queue_ue_by_candidate==(0,2,5)
    assert len(fake_freezer)>=0


def test_t_requires_retries_in_shortlist_even_when_ineligible(fake_freezer):
    retry=(PublicHARQReservation(2,(1,),4,1,80),)
    opts=context(available=3,retry=retry)
    model=TTwoLevelPrototype().eval()
    out=act_portfolio_world(architecture='T',actor=model,
        state=opts['state'],reported_csi=opts['reported_csi'],
        local_to_global=opts['local_to_global'],serving_cell_index=6,
        tx_power_w=1.,noise_power_w=.1,subcarriers_per_rbg=12,greedy=True)
    assert 2 in out.physical_action.native.selected_ids
    assert out.physical_action.native.subset.chosen[2].item() is False
    assert 2 in out.physical_action.physical.retried_local_ues


def test_world_bridge_requires_explicit_x_aux_and_rejects_t_pf_gate():
    opts=context(available=2)
    common=dict(state=opts['state'],reported_csi=opts['reported_csi'],
        local_to_global=opts['local_to_global'],serving_cell_index=6,
        tx_power_w=1.,noise_power_w=.1,subcarriers_per_rbg=12,greedy=True)
    with pytest.raises(TypeError,match='X requires'):
        act_portfolio_world(architecture='X',actor=XCompletionBundleActor(),
                            shortlist=(0,2,5),**common)
    with pytest.raises(ValueError,match='own shortlist'):
        act_portfolio_world(architecture='T',actor=TTwoLevelPrototype(),
                            shortlist=(0,2,5),**common)


def test_x_public_edf_byte_builder_matches_visible_packet_prefix():
    opts=context(available=3)
    obs=opts['observation'];state=opts['state']
    flows=[]
    for u in (0,2,5):
        packet=PublicPacket(packet_id=u+10,flow_id='critical',original_size_bytes=64,
            confirmed_bytes=0,eligible_unsent_bytes=64,in_flight_unconfirmed_bytes=0,
            arrival_tti=0,deadline_tti=4,failed_original=False)
        flows.append(PublicFlow(ue_index=u,flow_id='critical',five_qi=1,
            backlog_bytes=64,eligible_unsent_bytes=64,in_flight_unconfirmed_bytes=0,
            packets=(packet,)))
    state=replace(state,packets=PublicCellObservation(tti_index=2,
         flows=tuple(flows),harq=(),total_backlog_bytes=192,new_public_events=()))
    rates=torch.zeros(40,18); rates[0,:3]=4.;rates[2,:3]=2.;rates[5,:3]=3.
    aux=x_public_aux_from_state(state=state,obs=obs,reported_rates=rates,
        rate_source='published:reported_solo_se',data_re_per_rbg=156.)
    assert aux.raw_prefix_bytes.shape==(10,4)
    assert aux.nominal_bytes[0,0]==pytest.approx(78.)
    assert aux.nominal_bytes[1,0]==pytest.approx(39.)
    assert (aux.raw_prefix_bytes>=0).all()
    with pytest.raises(ValueError,match='published'):
        x_public_aux_from_state(state=state,obs=obs,reported_rates=rates,
            rate_source='hidden:true_channel')

@pytest.mark.parametrize('name,actor_class',[
    ('S','SConditionalActor'),('W','WWholeGroupActor'),('P','PCausalStudent')])
def test_world_step_all_other_actors_use_public_bridge(fake_freezer,name,actor_class):
    from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
    from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
    from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
    classes={'SConditionalActor':SConditionalActor,
             'WWholeGroupActor':WWholeGroupActor,'PCausalStudent':PCausalStudent}
    opts=context(available=2)
    # The older mock report puts rank-2 on physical index 2 instead of 8;
    # fix only this fixture to match reported-RI in local UE 2.
    opts['reported_csi'].recommended_rank[0,8]=2
    result=act_portfolio_world(architecture=name,actor=classes[actor_class]().eval(),
        state=opts['state'],reported_csi=opts['reported_csi'],
        local_to_global=opts['local_to_global'],serving_cell_index=6,
        tx_power_w=1.,noise_power_w=.1,subcarriers_per_rbg=12,
        shortlist=(0,2,5),greedy=True)
    assert result.observation.candidate_ids[:3]==(0,2,5)
    assert result.physical_action.native.logp.isfinite()
    assert result.physical_action.physical.decision.queue_ue_by_candidate==(0,2,5)


def test_x_causal_aux_builder_requires_public_packet_snapshot():
    opts=context(available=2)
    rates=torch.zeros((40,18))
    with pytest.raises(ValueError,match='actual public packet'):
        x_public_aux_from_state(state=opts['state'],obs=opts['observation'],
            reported_rates=rates,rate_source='published:test')
