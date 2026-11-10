"""CPU-only synthetic invariants; no claim of PHY performance."""
import torch
from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from test_phase6_r_actor import fullpool
from run_phase6_r_decision_diagnosis import SingleUserCap, first_stage


def test_single_user_cap_preserves_first_choice_and_legal_stop_replay():
    torch.manual_seed(77)
    model=RRelationalActor().eval()
    obs=from_phase4(fullpool(available=12,valid=(0,2),eligible=(0,2)),(0,2))
    with torch.no_grad():
        original=model(obs,greedy=True)
        capped=SingleUserCap(model)(obs,greedy=True)
    assert torch.equal(original.actions[0],capped.actions[0])
    assert torch.equal(capped.actions[1:],torch.zeros_like(capped.actions[1:]))
    assert int(((capped.actions>0).sum(0)>1).sum()) == 0
    assert capped.legal_masks.gather(2,capped.actions.unsqueeze(-1)).all()


def test_first_stage_logit_probe_detects_changed_parameters():
    torch.manual_seed(88)
    a=RRelationalActor().eval()
    b=RRelationalActor().eval()
    b.load_state_dict(a.state_dict())
    obs=from_phase4(fullpool(available=10,valid=(0,2),eligible=(0,2)),(0,2))
    with torch.no_grad():
        before=first_stage(a,obs)
        identical=first_stage(b,obs)
        assert torch.allclose(before['raw'],identical['raw'])
        b.decoder.stop.add_(1.0)
        after=first_stage(b,obs)
    assert torch.equal(before['legal'],after['legal'])
    assert float((before['raw']-after['raw']).abs().max())>0.0
    assert bool(torch.isfinite(after['probs']).all())


def test_single_user_cap_does_not_update_actor_weights():
    torch.manual_seed(99)
    model=RRelationalActor().eval()
    before=[p.detach().clone() for p in model.parameters()]
    obs=from_phase4(fullpool(available=11,valid=(0,2),eligible=(0,2)),(0,2))
    with torch.no_grad():
        _=SingleUserCap(model)(obs,greedy=True)
    assert all(torch.equal(p,old) for p,old in zip(model.parameters(),before))
