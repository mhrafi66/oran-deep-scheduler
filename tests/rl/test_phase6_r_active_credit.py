"""CPU-only invariants for the isolated active-cell actor advantage ablation."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.rl.phase6_r_active_credit import active_centered_actor_credit
from oran_scheduler.rl.phase6_r_physical_minibatch import RPhysicalPPOMinibatch


def mb_fixture():
    t = 3
    original = torch.zeros(t, 9, 21, 44)
    targets = original.clone()
    # Only stages (t0,s0), (t0,s1), (t1,s0), (t1,s1) are actually chosen.
    vals = (1., 3., -1., 5.)
    for (i, s), value in zip(((0,0),(0,1),(1,0),(1,1)), vals):
        targets[i,s,:3,0] = value
    genuine = torch.zeros(t,8,21,dtype=torch.bool)
    for (i,s) in ((0,0),(0,1),(1,0),(1,1)):
        genuine[i,s,0] = True
    present = torch.zeros(t,21,dtype=torch.bool)
    present[:2,0] = True
    # Missing fields are inert in this isolated deterministic function.
    return RPhysicalPPOMinibatch(
        timeline=(1,2,3), frames=tuple(),
        old_logp=torch.zeros(t,8,21), genuine=genuine,
        scalar_advantage=torch.full((t,8), -99.),
        value_targets=targets, value_valid=torch.ones_like(targets,dtype=torch.bool),
        frozen_values=original, feedback=torch.zeros(t,21,44), actor_presence=present,
    )


def test_only_real_actor_stages_centered_with_both_signs():
    mb = mb_fixture()
    fixed, stats = active_centered_actor_credit(mb, active_cells=3)
    mask=mb.genuine.any(-1)
    assert stats['genuine_actor_stages'] == 4
    assert stats['corrected_positive_stages'] >= 1
    assert stats['corrected_negative_stages'] >= 1
    assert torch.allclose(fixed.scalar_advantage[mask].mean(), torch.tensor(0.),atol=1e-6)
    assert torch.allclose(fixed.scalar_advantage[mask].std(unbiased=False), torch.tensor(1.),atol=1e-6)
    assert torch.count_nonzero(fixed.scalar_advantage[~mask]) == 0
    assert torch.equal(mb.scalar_advantage, torch.full((3,8), -99.))
    assert fixed.value_targets.data_ptr() == mb.value_targets.data_ptr()
    assert fixed.frozen_values.data_ptr() == mb.frozen_values.data_ptr()


def test_silent_cell_critic_predictions_do_not_affect_corrected_actor():
    mb = mb_fixture()
    before,_ = active_centered_actor_credit(mb,active_cells=3)
    shifted = mb.value_targets.clone()
    shifted[:,:,:3,0] += 100  # Adding common value to active rewards cancels on centering.
    shifted[:,:,3:,0] += 10000  # Completely different silent-cell heads.
    after,_ = active_centered_actor_credit(replace(mb,value_targets=shifted),active_cells=3)
    assert torch.allclose(before.scalar_advantage, after.scalar_advantage,atol=1e-5)


def test_rejects_actor_decisions_from_excluded_cells():
    mb = mb_fixture()
    new = mb.genuine.clone(); new[0,0,5] = True
    with pytest.raises(ValueError,match='excluded'):
        active_centered_actor_credit(replace(mb,genuine=new),active_cells=3)


def test_rejects_constant_actor_advantage():
    mb=mb_fixture()
    const=torch.zeros_like(mb.value_targets)
    with pytest.raises(ValueError,match='Uninformative'):
        active_centered_actor_credit(replace(mb,value_targets=const),active_cells=3)


def test_rejects_grad_link_to_critic():
    mb=mb_fixture()
    linked=mb.value_targets.clone().requires_grad_()
    with pytest.raises(ValueError,match='Frozen'):
        active_centered_actor_credit(replace(mb,value_targets=linked),active_cells=3)
