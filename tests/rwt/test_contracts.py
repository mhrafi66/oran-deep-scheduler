import copy,itertools,json,math,sys
from pathlib import Path
import os
import pytest
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/rl'),str(ROOT/'tests/portfolio')]
from test_phase6_r_actor import fullpool
from test_w_value_critic import public_world
from oran_scheduler.rl.phase6_r_actor import RRelationalActor,from_phase4
from oran_scheduler.rl.portfolio.rwt.curriculum import Curriculum,CohortData
from oran_scheduler.rl.portfolio.rwt.teacher import allocation_labels
from oran_scheduler.rl.portfolio.rwt.learner import PhysicalUnitValue,RWTLearner
from oran_scheduler.rl.portfolio.rwt.runtime import validate,make_actor,Pilot
from oran_scheduler.rl.portfolio.native_window import window_gae
from oran_scheduler.rl.portfolio.t_subset import subset_sample,subset_marginals,subset_kl
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor,group_catalogue
from oran_scheduler.rl.portfolio.network_models import capture_public_frame,initialize_phase4
from oran_scheduler.rl.portfolio.learning_core import w_vmpo_objectives
from oran_scheduler.utils.repro_trace import digest

@pytest.fixture(autouse=True)
def threads():torch.set_num_threads(1)

def cfg(arch='R',improved=True):
    return json.loads((ROOT/f'configs/rwt/pilots/{arch.lower()}_{"pf_temporal" if improved else "baseline"}_pilot.json').read_text())

def test_curriculum_rounding_and_complete_withdrawal():
    c=Curriculum(5)
    assert [c.phase(i)['name'] for i in range(5)]==['warm','taper','autonomous','autonomous','autonomous']
    assert [c.phase(i)['teacher_episodes'] for i in range(5)]==[4,1,0,0,0]
    assert [c.phase(i)['imitation_factor'] for i in range(5)]==[1,.5,0,0,0]
    c.next_cohort=2;other=Curriculum(5);other.load_state_dict(c.state_dict());assert other.state_dict()==c.state_dict()
    with pytest.raises(ValueError):Curriculum(6).load_state_dict(c.state_dict())

def test_origins_refuse_forged_on_policy_data():
    teacher=CohortData(None,(),'teacher_demonstration_data',{})
    with pytest.raises(ValueError,match='not behavior'):teacher.require_actor()
    with pytest.raises(ValueError):CohortData(None,(),'actor_on_policy_rollout_data',{}).require_teacher()

@pytest.mark.parametrize('arch',['R','W','T'])
def test_exact_teacher_conversion_legality_and_replay(arch):
    torch.manual_seed(12)
    full=fullpool(available=3,valid=tuple(range(12)),eligible=tuple(range(12)))
    ids=tuple(range(10));obs=from_phase4(full,ids)
    matrix=torch.full((8,18),-1,dtype=torch.long)
    matrix[:3,0]=torch.tensor([8,0,3]);matrix[0,1]=7
    labels=allocation_labels(matrix,arch);actor=make_actor(arch,'cpu')
    if arch=='T':
        chosen=torch.zeros(40,dtype=torch.bool);chosen[:10]=True
        out=actor(full,subset=chosen,allocation_actions=labels)
        assert out.selected_ids==ids
        trace=out.allocation_trace
        replay=actor(full,subset=chosen,allocation_actions=labels)
        torch.testing.assert_close(out.logp,replay.logp,rtol=0,atol=0)
    elif arch=='W':
        trace=actor(obs,groups=labels)
        assert torch.equal(actor.catalogue[trace.actions][0],torch.tensor([True,False,False,True,False,False,False,False,True,False]))
    else:trace=actor.rollout(obs,actions=labels)
    assert trace.legal_masks.gather(-1,trace.actions[...,None]).all()
    if arch!='W':
        assert trace.actions[0,2]==0 and trace.legal_masks[0,2,1:].any()
        assert not trace.legal_masks[1:,2,1:].any()
        assert trace.actions[3,0]==0
    bad=matrix.clone();bad[1,0]=8
    with pytest.raises(ValueError):allocation_labels(bad,arch)

def test_w_catalogue_every_cardinality_and_empty_mask():
    cat=group_catalogue();assert cat.shape==(1013,10)
    assert [int((cat.sum(-1)==k).sum()) for k in range(9)]==[math.comb(10,k) for k in range(9)]
    obs=from_phase4(fullpool(available=3), (0,2,5));actor=WWholeGroupActor()
    legal=actor.valid_groups(obs);assert legal[:,0].all();assert (legal[3:].sum(-1)==1).all()

@pytest.mark.parametrize('decay',[0.,.95,1.])
def test_physical_delayed_credit_and_nonterminal_bootstrap(decay):
    feedback=torch.zeros(4,21,44,dtype=torch.float64);feedback[-1,0,0]=.001024;feedback[-1,0,4]=-.001024
    v=torch.zeros_like(feedback);z=torch.zeros(21,44,dtype=torch.float64)
    targets=window_gae(feedback,v,[False,False,False,True],z,decay)
    assert targets[0,0,0]==pytest.approx(.001024*decay**3)
    torch.testing.assert_close(targets[:,:,0],-targets[:,:,4])
    if decay==1:torch.testing.assert_close(targets,feedback.sum(0).expand_as(feedback))
    b=torch.full_like(z,.2);truncated=window_gae(feedback[:2],v[:2],[False,False],b,decay)
    assert truncated[-1,0,0]==pytest.approx(.2)
    with pytest.raises(ValueError):window_gae(feedback,v,[False]*3+[True],b,decay)
    prefix=torch.tensor([.4,-.3,.2,.1],dtype=torch.float64);carry=targets[0,0,0]-prefix[-1]
    for j in reversed(range(3)):carry=prefix[j+1]-prefix[j]+carry
    assert carry+prefix[0]==pytest.approx(float(targets[0,0,0]))

def test_subset_exact_probability_gradient_and_delayed_positive_credit():
    logits=torch.tensor([-.2,.1,.3,.4],dtype=torch.float64,requires_grad=True);legal=torch.ones(4,dtype=torch.bool)
    chosen=torch.tensor([True,False,True,False]);law=subset_sample(logits,legal,2,chosen=chosen)
    derivative=torch.autograd.grad(law.logp,logits,retain_graph=True)[0]
    torch.testing.assert_close(derivative,chosen.double()-subset_marginals(logits,legal,2))
    allp=sum(float(subset_sample(logits,legal,2,chosen=torch.tensor([i in c for i in range(4)])).logp.exp()) for c in itertools.combinations(range(4),2))
    assert allp==pytest.approx(1)
    updated=logits.detach()+10*(.95**3*.001024)*derivative
    assert subset_sample(updated,legal,2,chosen=chosen).logp>law.logp
    assert float(subset_kl(logits,logits,legal,2))==pytest.approx(0,abs=1e-12)

def test_w_weights_are_directional_and_detached():
    a=torch.tensor([-.2,.1,.5,2.],requires_grad=True);lp=torch.zeros(4,requires_grad=True)
    loss,_,_,top,weight=w_vmpo_objectives(lp,a,torch.tensor(.5),torch.zeros(4),torch.tensor(1.))
    loss.backward();assert a.grad is None;assert lp.grad[top[-1]]<0 and not weight.requires_grad
    assert weight.max()>weight.min()

def test_value_units_zero_heads_and_independent_parameters():
    torch.manual_seed(12);critic=PhysicalUnitValue(conditioned=False);initialize_phase4(critic);critic.reset_heads()
    frame=capture_public_frame(public_world(2,second_ue=True));pred=critic(frame)
    assert torch.equal(pred,torch.zeros(21,44))
    target=torch.full_like(pred,.001024);opt=torch.optim.Adam(critic.parameters(),lr=2e-4)
    loss=critic.loss(pred*1024,target*1024,frame);loss.backward();opt.step()
    assert critic(frame)[:,0].mean()>0
    assert not target.requires_grad
    assert all(p.grad is None for p in RRelationalActor().parameters())

@pytest.mark.parametrize('arch',['R','W','T'])
def test_baseline_parity_and_optimizer_checkpoint(tmp_path,arch):
    config=cfg(arch,False)
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    torch.manual_seed(90);old=IndependentLearner(arch,make_actor(arch,'cpu'),config)
    torch.manual_seed(90);new=RWTLearner(arch,make_actor(arch,'cpu'),config)
    assert digest(old.actor.state_dict())==digest(new.actor.state_dict())
    assert digest(old.critic.state_dict())==digest(new.critic.state_dict())
    full=fullpool(available=2,valid=tuple(range(12)),eligible=tuple(range(12)))
    obs=full if arch=='T' else from_phase4(full,tuple(range(10)))
    a=old.actor(obs,greedy=True);b=new.actor(obs,greedy=True)
    torch.testing.assert_close(a.logp,b.logp,atol=0,rtol=0)
    opt=new.optimizers['actor'];(-b.logp).backward();opt.step()
    state=copy.deepcopy(new.state_dict());other=RWTLearner(arch,make_actor(arch,'cpu'),config);other.load_state_dict(state)
    assert digest(other.state_dict())==digest(new.state_dict())
    for learner in (new,other):
        learner.optimizers['actor'].zero_grad();(-learner.actor(obs,greedy=True).logp).backward();learner.optimizers['actor'].step()
    assert digest(other.state_dict())==digest(new.state_dict())

def test_config_fails_closed_full_scale_and_small_t_pool():
    config=cfg('T');validate(config);config['temporal']['users']=10
    with pytest.raises(ValueError):validate(config)
    config=cfg();config['cohorts']=6
    with pytest.raises(ValueError):validate(config)

@pytest.mark.parametrize('arch',['R','W','T'])
def test_strict_runtime_checkpoint_curriculum_and_rng(tmp_path,arch):
    pilot=Pilot(cfg(arch),ROOT,'cpu');path=tmp_path/'cohort.pt';pilot.save(path)
    expected=torch.rand(7);new=Pilot(cfg(arch),ROOT,'cpu');new.load(path)
    assert torch.equal(torch.rand(7),expected)
    assert digest(new.learner.state_dict())==digest(pilot.learner.state_dict())
    assert new.curriculum.state_dict()==pilot.curriculum.state_dict()
    with pytest.raises(FileExistsError):new.save(path)
    new.contract=copy.deepcopy(new.contract);new.contract['runtime']['installed_distributions_sha256']='changed'
    with pytest.raises(ValueError,match='provenance'):new.load(path)


# Provenance check against the file list recorded when the RWT release tree was cut. The released repository
# also carries the W and X additions and drops run logs, so the check is opt-in.
@pytest.mark.skipif(os.environ.get('ORAN_CHECK_PROVENANCE') != '1',
                    reason='provenance check for the original RWT release tree; set ORAN_CHECK_PROVENANCE=1')
def test_original_source_preserved_except_explicit_action_adapter():
    import hashlib
    old=json.loads((ROOT/'rwt_release/original_files.json').read_text())
    changed=[name for name,sha in old.items() if not (ROOT/name).exists() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    assert changed==['src/oran_scheduler/rl/portfolio/world_policy.py']


def test_imitation_uses_actual_adam_lr_taper_and_withdrawal():
    from types import SimpleNamespace
    from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioRecordedDecision
    from oran_scheduler.rl.portfolio.replay import replay_native_trace
    config=cfg();config['imitation_steps']=1
    learner=RWTLearner('R',make_actor('R','cpu'),config)
    obs=from_phase4(fullpool(available=2),(0,2,5))
    actions=torch.zeros(8,18,dtype=torch.long);actions[0,:2]=1
    with torch.no_grad():trace=learner.actor.rollout(obs,actions=actions)
    class Snap:
        architecture='R'
        native_trace=trace
        genuine=trace.legal_masks[...,1:].any((1,2))
        def replay(self,actor):return actor.rollout(obs,actions=actions)
    data=CohortData(SimpleNamespace(records=[SimpleNamespace(actors={0:Snap()})]),(),'teacher_demonstration_data',{})
    rows=learner.imitate(data,factor=.5)
    assert rows[0]['learning_rate']==config['imitation_lr']*.5
    assert rows[0]['genuine_labels']==4
    assert rows[0]['stop_gradient_alignment']['genuine_heads'][:2]==[2,2]
    assert all(g['lr']==config['imitation_lr']*.5 for g in learner.optimizers['imitation'].param_groups)
    with pytest.raises(ValueError,match='withdrawal'):learner.imitate(data,factor=0)


def test_su_teacher_seed_leaves_overlapping_mu_harq_to_native_bridge():
    from types import SimpleNamespace
    from oran_scheduler.rl.portfolio.rwt.teacher import su_new_data_allocation
    from oran_scheduler.rl.phase6_r_reported_pf import PublicACKPFHistory
    public=SimpleNamespace(harq=(SimpleNamespace(ue_index=0),SimpleNamespace(ue_index=1)))
    reservations=(SimpleNamespace(ue_index=0,rbgs=(0,1)),SimpleNamespace(ue_index=1,rbgs=(0,2)))
    rates=torch.ones(3,18)
    result=su_new_data_allocation(public=public,eligible=torch.ones(3,dtype=torch.bool),rates=rates,
        history=PublicACKPFHistory(3),reservations=reservations)
    assert (result[:,:3]==-1).all()
    assert int((result==2).sum())==9
    assert not bool(((result==0)|(result==1)).any())
    assert torch.equal(rates,torch.ones(3,18))
