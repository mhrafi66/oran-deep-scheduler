"""Regression tests: exact masked greedy-empty telemetry (never an action override)."""
import torch
import pytest
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_greedy_diagnostics import (
    audit_w_logits,summarize_w_diagnostics,WReadOnlyLogitRecorder)
from test_phase6_r_actor import fullpool


def observation(available=2):
    return from_phase4(fullpool(available=available),(0,2,5))


def test_greedy_empty_distinguished_from_no_legal_group():
    obs=observation()
    actor=WWholeGroupActor().eval()
    legal=actor.valid_groups(obs)
    scores=torch.zeros(18,1013)
    scores[:,0]=4.
    rec=audit_w_logits(actor,obs,scores)
    assert rec.legal_nonempty_rbgs==2
    assert rec.forced_empty_rbgs==16
    assert rec.empty_argmax_rbgs==2
    assert rec.nonempty_argmax_rbgs==0
    assert rec.mean_empty_logit_margin==pytest.approx(4.)
    assert 0 < rec.mean_nonempty_probability < 1
    summary=summarize_w_diagnostics([rec])
    assert summary['classification']=='GREEDY_EMPTY_ARGMAX'
    assert summary['greedy_empty_despite_legal_nonempty']==2


def test_nonempty_modes_distinguished_and_legality_respected():
    obs=observation()
    actor=WWholeGroupActor().eval()
    legal=actor.valid_groups(obs)
    g=int(torch.nonzero(legal[0,1:],as_tuple=False)[0,0])+1
    scores=torch.zeros(18,1013)
    scores[:2,g]=20.
    rec=audit_w_logits(actor,obs,scores)
    assert rec.nonempty_argmax_rbgs==2
    assert rec.empty_argmax_rbgs==0
    assert summarize_w_diagnostics([rec])['classification']=='GREEDY_NONEMPTY'
    forced=audit_w_logits(actor,observation(available=0),scores)
    assert forced.legal_nonempty_rbgs==0
    assert summarize_w_diagnostics([forced])['classification']=='NO_NONEMPTY_LEGAL_ACTIONS'


def test_recorder_is_read_only_and_restores_logits_method():
    obs=observation(available=1)
    torch.manual_seed(87)
    actor=WWholeGroupActor().eval()
    with torch.no_grad():
        original=actor(obs,greedy=True)
        with WReadOnlyLogitRecorder(actor) as rec:
            audited=actor(obs,greedy=True)
        again=actor(obs,greedy=True)
    assert len(rec.records)==1
    assert 'logits' not in actor.__dict__
    assert torch.equal(original.actions,audited.actions)
    assert torch.allclose(original.logp,audited.logp,atol=1e-6)
    assert torch.equal(original.actions,again.actions)
    assert torch.equal(original.allocation.candidate_by_user_slot,audited.allocation.candidate_by_user_slot)
    assert len(rec.records)==1


def test_nonfinite_logits_fail_closed():
    actor=WWholeGroupActor()
    x=torch.zeros(18,1013)
    x[0,0]=float('nan')
    with pytest.raises(ValueError,match='finite'):
        audit_w_logits(actor,observation(),x)
