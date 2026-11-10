import pytest
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.inference import PortfolioInferenceAdapter
from test_phase6_r_actor import fullpool


@pytest.mark.parametrize('architecture',['S','W','P'])
def test_inference_only_abi_and_no_fake_replay_likelihood(architecture):
    obs=from_phase4(fullpool(available=2),(0,2,5))
    wrapper=PortfolioInferenceAdapter(architecture).eval()
    result=wrapper(obs,greedy=True)
    assert result.actions.shape==(8,18)
    assert result.allocation.candidate_by_user_slot.shape==(8,18)
    assert torch.isnan(result.logp)
    assert torch.isnan(result.stage_logp).all()
    assert (result.allocation.candidate_by_user_slot[:,2:]==-1).all()
    with pytest.raises(ValueError,match='fixed greedy'):
        wrapper(obs,greedy=False)
    wrapper.train()
    with pytest.raises(RuntimeError,match='inference-only'):
        wrapper(obs)


@pytest.mark.parametrize('architecture',['X','T','R'])
def test_reject_wrong_inference_api(architecture):
    with pytest.raises(ValueError,match='Only S, W, P'):
        PortfolioInferenceAdapter(architecture)
