"""CPU tests for the link-level realism switches (simulator audit step 1)."""
from types import SimpleNamespace

import pytest
import torch

from oran_scheduler.simulator import phase4_causal_phy as cp
from oran_scheduler.simulator.phase4_radio_fidelity import (
    CQI_TABLE2_EFFICIENCY, OuterLoopLA, RadioFidelity, quantize_to_cqi_table,
)

import test_phase4_causal_phy as base
from test_phase4_causal_phy import avoid_sionna  # noqa: F401  (autouse: stub Sionna on CPU)


def test_default_is_legacy_and_reproduces_old_power_budget():
    f = RadioFidelity()
    assert f.is_legacy and f == RadioFidelity.legacy()
    assert f.power_per_subcarrier_w(216) == 10 ** ((44. - 30.) / 10) / 216
    assert f.noise_per_subcarrier_w(30e3) == 1.380649e-23 * 294. * 30e3


def test_realistic_spreads_power_over_full_carrier_and_adds_noise_figure():
    f = RadioFidelity.realistic()
    assert not f.is_legacy
    assert f.power_per_subcarrier_w(216) == pytest.approx(10 ** 1.4 / (273 * 12))
    assert f.noise_per_subcarrier_w(30e3) == pytest.approx(1.380649e-23 * 294. * 30e3 * 10 ** 0.9)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        RadioFidelity(data_re_per_prb=150)
    with pytest.raises(ValueError):
        RadioFidelity(olla_bler_target=1.0)


def test_cqi_quantization_rounds_down_per_layer():
    rates = torch.tensor([0.1, 1.0, 7.5, 9.0, 15.0])
    layers = torch.tensor([1., 1., 1., 2., 2.])
    out = quantize_to_cqi_table(rates, layers)
    expected = torch.tensor([0.0, 0.8770, 7.4063, 2 * 3.9023, 2 * 7.4063])
    assert torch.allclose(out, expected)
    assert set(out[:3].tolist()) <= set(torch.tensor(CQI_TABLE2_EFFICIENCY).tolist())


def _msg(ack, attempt=1, ue=3):
    return SimpleNamespace(cell=0, ue=ue, attempt=attempt, ack=ack)


def test_olla_steps_follow_the_bler_target():
    olla = OuterLoopLA(RadioFidelity(olla=True))
    olla.update([_msg(False)])
    assert olla.offset(0, 3) == pytest.approx(1.0)
    olla.update([_msg(True)] * 9)
    assert olla.offset(0, 3) == pytest.approx(0.0, abs=1e-12)  # 1 NACK per 9 ACKs = 10% BLER
    olla.update([_msg(False, attempt=2)])                      # retransmissions are ignored
    assert olla.offset(0, 3) == pytest.approx(0.0, abs=1e-12)
    assert olla.offset(0, 4) == 0.0


def test_olla_offset_is_clamped():
    olla = OuterLoopLA(RadioFidelity(olla=True, olla_offset_limit_db=3.0))
    olla.update([_msg(False)] * 10)
    assert olla.offset(0, 3) == 3.0


def test_olla_offset_lowers_the_selected_mcs_only():
    alloc, candidate, csi, true_h = base.setup_two_users()
    plan = base.make_plan(alloc, candidate, csi)
    actual = cp.decode_frozen_plan(plan, current_h_freq=true_h, physical_tti=1)
    config = SimpleNamespace(num_slot_ofdm_symbols=14, mcs_table_index=2, mcs_category=1)
    plain = cp.finalize_causal_whole_grant_links(plan=plan, outcome=actual, config=config,
                                                 link_blocks_factory=base.fake_blocks)
    corrected = cp.finalize_causal_whole_grant_links(plan=plan, outcome=actual, config=config,
                                                     link_blocks_factory=base.fake_blocks,
                                                     sinr_offset_db_by_candidate={0: 30.0})
    assert plain[0].mcs_index == 10 and corrected[0].mcs_index == 2
    assert corrected[1].mcs_index == plain[1].mcs_index


def _receive_with_covariance(h, W, p, n, cov):
    product = torch.einsum('sclrt,tk->sclrk', h, W)
    signal = torch.diagonal(product, dim1=2, dim2=4).abs().square().sum(dim=2) * (p / W.shape[1])
    if cov is None:
        return signal / n
    disturbance = torch.diagonal(cov, dim1=-2, dim2=-1).real.mean(-1)  # [symbol, sc, layer]
    return signal / (n + disturbance)


def test_measured_interference_lowers_predicted_sinr(monkeypatch):
    monkeypatch.setattr(cp, '_receive_sinr', _receive_with_covariance)
    alloc, candidate, csi, _ = base.setup_two_users()
    quiet = base.make_plan(alloc, candidate, csi)
    measured = torch.zeros((2, 18))
    measured[0] = 0.9  # UE0 sees strong neighbours; UE1 none
    loud = base.make_plan(alloc, candidate, csi, reported_interference_w=measured)
    q0, l0 = quiet.bands[1].predicted_sinr, loud.bands[1].predicted_sinr   # RBG1: UE0 alone
    assert torch.allclose(l0, q0 * 0.1 / (0.1 + 0.9))
    # Scalar zero floor and an all-zero tensor give the same plan.
    zero = base.make_plan(alloc, candidate, csi, reported_interference_w=torch.zeros((2, 18)))
    for a, b in zip(quiet.bands, zero.bands):
        assert torch.equal(a.predicted_sinr, b.predicted_sinr) and a.alpha == b.alpha


def test_measured_interference_shape_is_checked():
    alloc, candidate, csi, _ = base.setup_two_users()
    with pytest.raises(ValueError):
        base.make_plan(alloc, candidate, csi, reported_interference_w=torch.zeros((2, 17)))
    with pytest.raises(ValueError):
        base.make_plan(alloc, candidate, csi, reported_interference_w=-torch.ones((2, 18)))
