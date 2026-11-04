"""Variable-boundary exact GAE math for 44 raw reward/cost components."""
from __future__ import annotations
import pytest
import torch
from oran_scheduler.rl.phase4_trace import (
    Phase4TraceRow, compute_phase4_gae, make_tti_trace,
)


def test_internal_steps_do_not_discount_real_reward():
    for n in (0, 1, 8, 16, 100):
        rows = make_tti_trace(prefix_count=n, reward=2., costs=(0.,)*43,
                              terminated=True)
        v = torch.zeros(len(rows)+1, 44, dtype=torch.float64)
        a, target = compute_phase4_gae(rows=rows, values=v)
        assert torch.allclose(a[:,0], torch.full((len(rows),), 2., dtype=torch.float64))
        assert bool((a[:, 1:] == 0).all())
        assert torch.equal(a, target)


def test_two_physical_boundaries_have_lambda_095_only_between_ttis():
    rows = (Phase4TraceRow(False), Phase4TraceRow(True, False, (1.,) + (0.,)*43),
            Phase4TraceRow(False), Phase4TraceRow(True, True, (3.,) + (0.,)*43))
    v = torch.zeros(len(rows)+1, 44, dtype=torch.float64)
    a, _ = compute_phase4_gae(rows=rows, values=v)
    assert a[0,0] == pytest.approx(1. + .95*3.)
    assert a[1,0] == pytest.approx(1. + .95*3.)
    assert a[2,0] == pytest.approx(3.)
    assert a[3,0] == pytest.approx(3.)


def test_truncation_bootstraps_and_terminal_does_not():
    for terminated, expected in ((False, 11.), (True, 1.)):
        rows = make_tti_trace(prefix_count=1, reward=1., costs=(0.,)*43,
                              terminated=terminated)
        v = torch.zeros(3, 44)
        v[2,0] = 10.
        a, _ = compute_phase4_gae(rows=rows, values=v)
        assert a[1,0] == pytest.approx(expected)
        assert a[0,0] == pytest.approx(expected)


def test_internal_reward_and_fake_terminal_rejected():
    with pytest.raises(ValueError, match='internal zero-time'):
        compute_phase4_gae(
            rows=(Phase4TraceRow(False, False, (1.,)+(0.,)*43),
                  Phase4TraceRow(True, True, (0.,)*44)),
            values=torch.zeros(3,44),
        )
    with pytest.raises(ValueError, match='last physical'):
        compute_phase4_gae(
            rows=(Phase4TraceRow(False, True),
                  Phase4TraceRow(True, False, (0.,)*44)),
            values=torch.zeros(3,44),
        )
