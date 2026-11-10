"""Regression: whole-group rank legality on both CPU and allocated CUDA."""
import pytest
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from test_phase6_r_actor import fullpool


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_w_group_rank_legality_and_end_to_end_inference(device):
    if device == 'cuda:0' and not torch.cuda.is_available():
        pytest.skip('CUDA allocated GPU not available in this test environment')
    obs = from_phase4(fullpool(available=3), (0, 2, 5)).to(device)
    assert obs.ranks.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
    actor = WWholeGroupActor().to(device).eval()
    with torch.no_grad():
        legal = actor.valid_groups(obs)
        assert legal.shape == (18, 1013) and legal.device == obs.ue.device
        assert legal[:,0].all()
        assert not legal[3:,1:].any()
        trace = actor(obs, greedy=True)
        replay = actor.rollout(obs, groups=trace.actions)
    assert trace.actions.shape == (18,)
    assert torch.isfinite(trace.logp)
    assert torch.allclose(trace.logp, replay.logp, atol=1e-5)
    assert torch.equal(trace.allocation.candidate_by_user_slot,
                       replay.allocation.candidate_by_user_slot)
