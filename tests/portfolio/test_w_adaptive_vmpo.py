"""Phase-IV W v0.9: physical-return V-MPO eta/alpha and resume boundaries."""
from __future__ import annotations

import copy
import io

import pytest
import torch

from test_physical_bridge import fake_freezer
from test_w_physical_vmpo import recorded_w_cohort
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.w_adaptive_vmpo import (
    WAdaptiveVMPOPrices, w_adaptive_vmpo_step,
)
from oran_scheduler.rl.portfolio.w_physical_vmpo import make_w_physical_actor_batch


def test_temperature_dual_uses_only_frozen_world_return_contrast():
    prices=WAdaptiveVMPOPrices(eta_init=1.,epsilon_e=.1)
    advantages=torch.tensor([-5.,-2.,1.,3.],requires_grad=True)
    before=float(prices.eta().detach())
    optimizer=torch.optim.Adam([prices.raw_eta],lr=1e-2)
    optimizer.zero_grad()
    loss=prices.temperature_loss(advantages)
    loss.backward()
    assert prices.raw_eta.grad is not None
    assert torch.isfinite(prices.raw_eta.grad)
    assert advantages.grad is None  # frozen physical GAE; no future reward gradients
    optimizer.step()
    assert float(prices.eta().detach())>0
    assert float(prices.eta().detach())!=pytest.approx(before,abs=1e-8)
    with pytest.raises(ValueError,match='contrast'):
        prices.temperature_loss(torch.ones(4))
    with pytest.raises(ValueError,match='>=2'):
        prices.temperature_loss(torch.zeros(1))


def test_positive_kl_multiplier_moves_up_only_above_budget():
    prices=WAdaptiveVMPOPrices(alpha_init=.1,epsilon_kl=.02)
    optimizer=torch.optim.SGD([prices.raw_alpha],lr=1.)
    initial=float(prices.alpha().detach())
    optimizer.zero_grad()
    prices.multiplier_loss(torch.tensor(.12)).backward()
    optimizer.step()
    higher=float(prices.alpha().detach())
    assert higher>initial  # violated constraint => stronger KL penalty
    optimizer.zero_grad()
    prices.multiplier_loss(torch.tensor(.0)).backward()
    optimizer.step()
    assert float(prices.alpha().detach())<higher  # feasible => penalty decreases
    with pytest.raises(ValueError,match='KL'):
        prices.multiplier_loss(torch.tensor(float('nan')))
    with pytest.raises(ValueError,match='budget'):
        WAdaptiveVMPOPrices(epsilon_e=0.)


def test_adaptive_real_feedback_actor_and_duals_cpu(fake_freezer):
    torch.manual_seed(456)
    actor=WWholeGroupActor()
    trajectory=recorded_w_cohort(actor)
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    batch=make_w_physical_actor_batch(trajectory,torch.zeros(21,43),
                                      allow_zero_baseline_diagnostic=True)
    prices=WAdaptiveVMPOPrices()
    aopt=torch.optim.Adam(actor.parameters(),lr=1e-4)
    eopt=torch.optim.Adam([prices.raw_eta],lr=2e-3)
    kopt=torch.optim.Adam([prices.raw_alpha],lr=2e-3)
    result=w_adaptive_vmpo_step(actor=actor,reference=reference,
                                actor_optimizer=aopt,prices=prices,
                                eta_optimizer=eopt,alpha_optimizer=kopt,batch=batch)
    assert result.accepted
    assert result.actor_changed_tensors>0
    assert result.actor_gradient_norm>0
    assert result.reference_kl_before==pytest.approx(0,abs=1e-6)
    assert 0<=result.reference_kl_after<.02
    assert result.eta_after>0 and result.alpha_after>0
    assert result.eta_after!=result.eta_before
    assert result.alpha_after!=result.alpha_before
    assert result.elite_world_ttis==(3,2) or set(result.elite_world_ttis)=={2,3}
    assert result.physical_world_ttis==6
    assert all(p.grad is None for p in reference.parameters())

    # Checkpoint only safe tensor/primitive state; reload optimizer moments and
    # both adaptive variables into distinct objects without parameter aliasing.
    buffer=io.BytesIO()
    torch.save(dict(actor=actor.state_dict(),prices=prices.state_dict(),
                    actor_optimizer=aopt.state_dict(),
                    eta_optimizer=eopt.state_dict(),alpha_optimizer=kopt.state_dict()),buffer)
    buffer.seek(0)
    state=torch.load(buffer,weights_only=True,map_location='cpu')
    restored=WWholeGroupActor()
    r_prices=WAdaptiveVMPOPrices()
    r_actor_opt=torch.optim.Adam(restored.parameters(),lr=1e-4)
    r_eopt=torch.optim.Adam([r_prices.raw_eta],lr=2e-3)
    r_kopt=torch.optim.Adam([r_prices.raw_alpha],lr=2e-3)
    restored.load_state_dict(state['actor'])
    r_prices.load_state_dict(state['prices'])
    r_actor_opt.load_state_dict(state['actor_optimizer'])
    r_eopt.load_state_dict(state['eta_optimizer'])
    r_kopt.load_state_dict(state['alpha_optimizer'])
    assert all(torch.equal(x,y) for x,y in zip(restored.parameters(),actor.parameters()))
    assert float(r_prices.alpha().detach())==pytest.approx(result.alpha_after)
    assert float(r_prices.eta().detach())==pytest.approx(result.eta_after)
    assert len(r_actor_opt.state)>0
    assert len(r_eopt.state)>0 and len(r_kopt.state)==0
    assert result.alpha_after == pytest.approx(max(0., result.alpha_before + .01*(result.reference_kl_after-prices.epsilon_kl)), abs=1e-7)
    assert int(next(iter(r_eopt.state.values()))['step']) == 10


def test_bad_behavior_reference_fails_without_modifying_duals_or_actor(fake_freezer):
    torch.manual_seed(789)
    actor=WWholeGroupActor()
    trajectory=recorded_w_cohort(actor)
    reference=copy.deepcopy(actor).eval().requires_grad_(False)
    with torch.no_grad():
        reference.member[0].weight.mul_(0.)
    batch=make_w_physical_actor_batch(trajectory,torch.zeros(21,43),
                                      allow_zero_baseline_diagnostic=True)
    prices=WAdaptiveVMPOPrices()
    actor_before=[p.detach().clone() for p in actor.parameters()]
    eta_before=prices.eta().detach().clone()
    alpha_before=prices.alpha().detach().clone()
    with pytest.raises(ValueError,match='does not reproduce recorded behavior'):
        w_adaptive_vmpo_step(actor=actor,reference=reference,
            actor_optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4),
            prices=prices,
            eta_optimizer=torch.optim.Adam([prices.raw_eta],lr=2e-3),
            alpha_optimizer=torch.optim.Adam([prices.raw_alpha],lr=2e-3),
            batch=batch)
    assert all(torch.equal(p,x) for p,x in zip(actor.parameters(),actor_before))
    assert torch.equal(prices.eta(),eta_before)
    assert torch.equal(prices.alpha(),alpha_before)


def test_atomic_cpu_rng_snapshot_is_weights_only_loadable(tmp_path):
    import random
    import numpy as np
    from run_phase4_w_adaptive_cohorts import (
        _atomic_torch_save, _numpy_state_save, _numpy_state_restore,
        source_hash,
    )
    torch.manual_seed(65)
    random.seed(74)
    np.random.seed(83)
    package = {
        'schema':'test-only',
        'source_sha256':source_hash(),
        'torch_rng':torch.get_rng_state().clone(),
        'numpy_rng':_numpy_state_save(),
        'python_rng':random.getstate(),
    }
    path=tmp_path/'checkpoint.pt'
    _atomic_torch_save(package,path)
    assert path.exists() and not path.with_suffix('.incomplete').exists()
    a=float(torch.rand(1));b=float(np.random.rand());c=random.random()
    saved=torch.load(path,weights_only=True,map_location='cpu')
    assert saved['source_sha256']==source_hash()
    torch.set_rng_state(saved['torch_rng'])
    _numpy_state_restore(saved['numpy_rng'])
    random.setstate(saved['python_rng'])
    assert float(torch.rand(1))==pytest.approx(a,abs=0.)
    assert float(np.random.rand())==pytest.approx(b,abs=0.)
    assert random.random()==pytest.approx(c,abs=0.)
