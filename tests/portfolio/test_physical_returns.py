"""Pure physical-time target tests: no claim of neural learning or GPU PHY."""

from types import MappingProxyType
import pytest
import torch

from oran_scheduler.rl.portfolio.physical_trajectory import (
    PortfolioPhysicalTrajectory, PortfolioPhysicalTTIRecord,
)
from oran_scheduler.rl.portfolio.physical_returns import (
    completed_cohort_targets, physical_boundary_gae,
    assert_original_packet_reward_reconciles,
)


def cohort(*, terminal=True, inconsistent_duals=False):
    records = []
    for t in range(5):
        feedback = torch.zeros(21, 44, dtype=torch.float64)
        if t == 3:
            feedback[6, 0] = 8.0  # Delayed genuine completion feedback
        if t == 1:
            feedback[1, 1] = 2.0  # Cost for non-active cell still matters
        actors = {}
        if t in (1, 2):
            # Only the dual version is accessed by target generation.
            from types import SimpleNamespace
            actors = {6: SimpleNamespace(dual_version=(2 if t == 2 and inconsistent_duals else 1))}
        records.append(PortfolioPhysicalTTIRecord(
            tti_index=t, feedback=feedback, actors=MappingProxyType(actors),
            terminated=terminal and t == 4,
        ))
    return PortfolioPhysicalTrajectory('X', tuple(records))


def test_complete_cohort_delayed_ack_and_all_cell_constraint():
    dual = torch.zeros(21, 43, requires_grad=True)
    with torch.no_grad():
        dual[1, 0] = .5
    x = completed_cohort_targets(cohort(), dual)
    assert x.feedback.shape == (5, 21, 44)
    assert x.component_returns.shape == (5, 21, 44)
    assert x.actor_presence.nonzero().tolist() == [[1, 6], [2, 6]]
    assert x.dual_version == 1
    assert x.component_returns[0, 6, 0] == 8
    assert x.component_returns[2, 6, 0] == 8
    assert x.component_returns[4, 6, 0] == 0
    assert x.component_returns[0, 1, 1] == 2
    assert x.world_returns[0].item() == pytest.approx((8 - .5 * 2) / 21)
    assert x.world_returns[2].item() == pytest.approx(8 / 21)
    assert not x.world_returns.requires_grad
    assert dual.grad is None


def test_finished_only_frozen_duals_and_value_shapes():
    with pytest.raises(ValueError, match='before terminal'):
        completed_cohort_targets(cohort(terminal=False), torch.zeros(21, 43))
    with pytest.raises(ValueError, match='Dual version'):
        completed_cohort_targets(cohort(inconsistent_duals=True), torch.zeros(21, 43))
    with pytest.raises(ValueError, match='43 original-demand'):
        completed_cohort_targets(cohort(), torch.zeros(3, 43))
    with pytest.raises(ValueError, match='nonnegative'):
        completed_cohort_targets(cohort(), -torch.ones(21, 43))


def test_physical_boundary_gae_and_terminal_bootstrap():
    x = completed_cohort_targets(cohort(), torch.zeros(21, 43))
    v = torch.zeros(6, 21, 44, requires_grad=True)
    gae = physical_boundary_gae(x, v, trace_lambda=.95)
    assert gae.component_advantages.shape == (5, 21, 44)
    assert gae.component_value_targets.shape == (5, 21, 44)
    assert gae.component_advantages[2, 6, 0].item() == pytest.approx(8 * .95)
    assert gae.component_advantages[1, 6, 0].item() == pytest.approx(8 * .95**2)
    assert gae.world_advantages[2].item() == pytest.approx(8 * .95 / 21)
    full = physical_boundary_gae(x, v, trace_lambda=1.)
    assert torch.allclose(full.component_value_targets, x.component_returns)
    assert not gae.world_advantages.requires_grad
    bad = v.detach().clone()
    bad[-1, 0, 0] = 1.
    with pytest.raises(ValueError, match='zero postterminal'):
        physical_boundary_gae(x, bad)
    with pytest.raises(ValueError, match=r'TTIs\+1'):
        physical_boundary_gae(x, torch.zeros(5, 21, 44))
    with pytest.raises(ValueError, match='trace factor'):
        physical_boundary_gae(x, v, trace_lambda=1.5)


def test_reward_reconciliation_detects_ledger_error():
    x = completed_cohort_targets(cohort(), torch.zeros(21, 43))
    # Synthetic 8.0 feedback corresponds to 1,000,000 original bytes.
    assert_original_packet_reward_reconciles(x, 1_000_000)
    with pytest.raises(ValueError, match='reward/ledger mismatch'):
        assert_original_packet_reward_reconciles(x, 64)
    with pytest.raises(ValueError, match='nonnegative integer'):
        assert_original_packet_reward_reconciles(x, -1)
