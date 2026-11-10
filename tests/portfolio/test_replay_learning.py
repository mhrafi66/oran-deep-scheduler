import pytest
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.replay import replay_native_trace
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor,XPublicAux
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
from test_phase6_r_actor import fullpool


def test_all_five_exact_replay_preserves_native_probability_and_physical_identity():
    torch.manual_seed(991)
    pool=fullpool(available=3,valid=(0,2,5),eligible=(0,2,5))
    obs=from_phase4(pool,(0,2,5))
    raw=torch.zeros(10,4);raw[obs.ue_valid&obs.eligible,0]=64.
    nominal=torch.zeros(10,18);nominal[obs.ue_valid&obs.eligible,:3]=40.
    xaux=XPublicAux(raw,nominal,'published:replay-test')
    for name,actor in [('S',SConditionalActor()),('W',WWholeGroupActor()),
                       ('X',XCompletionBundleActor()),('P',PCausalStudent()),
                       ('T',TTwoLevelPrototype())]:
        old_obs=pool if name=='T' else obs
        with torch.no_grad():
            old=actor(old_obs,xaux,greedy=False) if name=='X' else actor(old_obs,greedy=False)
        actor.zero_grad(set_to_none=True)
        current=replay_native_trace(name,actor,old_obs,old,x_aux=xaux if name=='X' else None)
        assert torch.allclose(current.logp,old.logp,atol=1e-5),name
        assert current.logp.requires_grad,name
        current.logp.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters()),name


def test_replay_wrong_architecture_fails_closed():
    pool=fullpool(available=2)
    obs=from_phase4(pool,(0,2,5))
    s=SConditionalActor()
    with torch.no_grad():tr=s(obs,greedy=True)
    with pytest.raises(TypeError):
        replay_native_trace('W',s,obs,tr)
    with pytest.raises(ValueError):
        replay_native_trace('S',s,obs,tr,required_retries=(2,))
