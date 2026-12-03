from dataclasses import replace
from types import SimpleNamespace as NS
import torch
import pytest
from oran_scheduler.rl.portfolio.s_teacher import s_reported_pf_demo,demonstrate
from oran_scheduler.rl.phase6_r_reported_pf import PublicACKPFHistory
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.prefix_training import initial_prefix,ordered_prefixes
from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTTIRecord
from oran_scheduler.rl.phase6_r_actor import from_phase4
from test_phase6_r_actor import fullpool
from test_physical_bridge import fake_freezer
from test_physical_trajectory import snapshot
from test_x_t_world import aux_for

def test_s_pf_demonstration_matches_ack_history_and_nine_rbg_cap():
    obs=from_phase4(fullpool(available=18),(0,2,5))
    obs=replace(obs,eligible=obs.ue_valid.clone())
    rates=torch.ones(6,18)
    rates[0]=2
    hist=PublicACKPFHistory(6)
    hist.averages[0]=8.
    state=NS(packets=NS(harq=()),retry_reservations=())
    acts=s_reported_pf_demo(obs,state,rates,hist)
    # Equal scores give lower stable UE 2 the first nine and UE 5 the rest.
    matrix=torch.stack((acts[0,0],acts[0,1]),dim=1).flatten()
    assert matrix.tolist()==[2]*9+[3]*9
    assert not acts[1:].any()
    assert not torch.equal(demonstrate(obs,0),acts)

def test_x_legacy_head_roundtrips_and_new_stop_sees_context():
    actor=XCompletionBundleActor().eval()
    legacy={k:v.clone() for k,v in actor.state_dict().items() if k not in ('head.legacy_goal_scores','head.goal_stop_embedding')}
    old=XCompletionBundleActor().eval()
    old.load_state_dict(legacy,strict=True)
    assert old.head.legacy_goal_scores and not actor.head.legacy_goal_scores
    loaded=XCompletionBundleActor().eval()
    loaded.load_state_dict(old.state_dict(),strict=True)
    obs=from_phase4(fullpool(available=3),(0,2,5))
    aux=aux_for(obs)
    for model in (old,loaded):
        trace=model(obs,aux,greedy=True)
        if model is old:ref=trace
        else:assert torch.equal(ref.component_logps,trace.component_logps)
    context=torch.zeros(64,requires_grad=True)
    actor.head.goal_logits(torch.zeros(10,4,104),context)[0].backward()
    assert context.grad.abs().sum()>0 and actor.head.goal_stop_embedding.grad.abs().sum()>0

def test_x_pending_goal_and_physical_boundary_match_actor_order(fake_freezer):
    torch.manual_seed(312)
    actor=XCompletionBundleActor()
    with torch.no_grad():actor.head.goal_stop.fill_(-50.)
    snap,_,_=snapshot('X',model=actor)
    rec=PortfolioPhysicalTTIRecord(0,torch.zeros(21,44),{6:snap},False)
    examples={x.component:x.prefix for x in ordered_prefixes(rec)}
    assert torch.equal(initial_prefix(rec).position,examples[0].position)
    assert examples[0].position[6].tolist()==[0.,0.,1.,0.]
    u=snap.observation.candidate_ids[(int(snap.native_trace.goal_actions[0])-1)//4]
    assert not examples[1].targeted[6,u] and examples[1].goal_depth[6,u]>0
    assert examples[2].targeted[6,u] and not examples[2].goal_depth.any()
    if 8 in examples:assert examples[8].position[6].tolist()==[0.,1.,0.,0.]

def test_x_replay_rejects_changes_to_unchosen_support(fake_freezer):
    actor=XCompletionBundleActor()
    with torch.no_grad():actor.head.goal_stop.fill_(-50.)
    snap,_,_=snapshot('X',model=actor)
    old=snap.native_trace
    changed=list(old.proposals)
    changed[0]=changed[0]+((17,),)
    altered=replace(snap,native_trace=replace(old,proposals=tuple(changed)))
    with pytest.raises(ValueError,match='support'):altered.replay(actor)
