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


def test_background_cell_adds_full_load_isotropic_interference():
    """A BackgroundCell is silent for scheduling but radiates P/T * H H^H."""
    from oran_scheduler.simulator.phase4_coupled_phy import (
        BackgroundCell, SilentCell, scheduled_interference_covariance)
    g = torch.Generator().manual_seed(3)
    h = torch.randn((2, 1, 3, 3, 4, 8), dtype=torch.complex64, generator=g)   # [UE, sym, SC, BS, RX, TX]
    quiet = {0: SilentCell(0, 0), 1: SilentCell(1, 0), 2: SilentCell(2, 0)}
    loud = {0: SilentCell(0, 0), 1: SilentCell(1, 0), 2: BackgroundCell(2, 0, 2.0)}
    assert isinstance(loud[2], SilentCell)
    zero = scheduled_interference_covariance(all_bs_channel=h, serving_cell_index=0, rbg_index=0,
                                             transmissions=quiet)
    assert torch.count_nonzero(zero) == 0
    cov = scheduled_interference_covariance(all_bs_channel=h, serving_cell_index=0, rbg_index=0,
                                            transmissions=loud)
    hn = h[:, :, :, 2]
    expected = (2.0 / 8) * hn @ hn.mH
    assert torch.allclose(cov, expected, atol=1e-5)
    # Own cell as background is ignored (never self-interference).
    own = scheduled_interference_covariance(all_bs_channel=h, serving_cell_index=2, rbg_index=0,
                                            transmissions=loud)
    assert torch.count_nonzero(own) == 0


def test_realistic_preset_includes_background_load():
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    assert RadioFidelity.realistic().background_load and not RadioFidelity.legacy().background_load


def test_olla_fast_start_uses_big_steps_until_first_ack():
    from oran_scheduler.simulator.phase4_radio_fidelity import OuterLoopLA, RadioFidelity
    msg = lambda ack, ue=0: SimpleNamespace(attempt=1, cell=0, ue=ue, ack=ack)
    olla = OuterLoopLA(RadioFidelity(olla=True, olla_fast_start_step_db=3.0))
    olla.update([msg(False), msg(False)])
    assert olla.offset(0, 0) == pytest.approx(6.0)
    olla.update([msg(True), msg(False)])
    assert olla.offset(0, 0) == pytest.approx(6.0 - 1 / 9 + 1.0)
    plain = OuterLoopLA(RadioFidelity(olla=True))
    plain.update([msg(False), msg(False)])
    assert plain.offset(0, 0) == pytest.approx(2.0)


def test_olla_cell_prior_starts_new_ues_from_cell_mean():
    from oran_scheduler.simulator.phase4_radio_fidelity import OuterLoopLA, RadioFidelity
    msg = lambda ack, ue: SimpleNamespace(attempt=1, cell=0, ue=ue, ack=ack)
    olla = OuterLoopLA(RadioFidelity(olla=True, olla_cell_prior=True))
    olla.update([msg(False, 0)] * 4 + [msg(False, 1)] * 2)
    # UE 1 started from UE 0's 4 dB, so it ends at 6 dB; a new UE starts at the mean, 5 dB.
    assert olla.offset(0, 1) == pytest.approx(6.0)
    assert olla.offset(0, 5) == pytest.approx(5.0)
    assert olla.offset(1, 5) == 0.0                      # other cell: no data
    olla.update([msg(False, 5)])
    assert olla.offset(0, 5) == pytest.approx(6.0)


def test_realistic_preset_is_the_validated_step1_setting():
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    f = RadioFidelity.realistic()
    assert f.interference_measurement == 'scheduled' and f.interference_filter == 0.2
    assert f.olla and f.olla_fast_start_step_db == 3.0 and f.olla_cell_prior


# --- step 1b: CQI-based rank, OLLA rank fallback, report reuse, speed mix ---

def _modes(first_db, second_db):
    """[UE=1, RBG=18, 2] mode SINRs (linear) with the given values in dB."""
    m = torch.tensor([10 ** (first_db / 10), 10 ** (second_db / 10)])
    return m.expand(1, 18, 2).clone()


def test_cqi_rank_picks_rank_one_when_second_layer_is_weak():
    from oran_scheduler.simulator.phase4_radio_fidelity import cqi_rank_selection
    w = torch.ones(18)
    rank, rate = cqi_rank_selection(_modes(5.0, -10.0), w)
    assert rank.tolist() == [1]
    assert torch.allclose(rate, quantize_to_cqi_table(torch.log2(torch.tensor(1 + 10 ** 0.5)), 1).expand(1, 18))
    rank, _ = cqi_rank_selection(_modes(25.0, 22.0), w)
    assert rank.tolist() == [2]


def test_shannon_would_pick_rank_two_where_cqi_rule_picks_rank_one():
    # Cell-edge style: rank 2 has a slightly larger Shannon sum but quantises worse.
    from oran_scheduler.simulator.phase4_radio_fidelity import cqi_rank_selection
    m = _modes(3.0, 0.0)
    one = torch.log2(1 + m[..., 0]).sum()
    two = torch.log2(1 + m / 2).sum()
    assert two > one
    assert cqi_rank_selection(m, torch.ones(18))[0].tolist() == [1]


def test_olla_backoff_lowers_rank():
    from oran_scheduler.simulator.phase4_radio_fidelity import cqi_rank_selection
    m, w = _modes(24.0, 20.0), torch.ones(18)
    assert cqi_rank_selection(m, w)[0].tolist() == [2]
    assert cqi_rank_selection(m, w, torch.tensor([10.0]))[0].tolist() == [2]   # 14 + 10 dB layers still win
    assert cqi_rank_selection(m, w, torch.tensor([22.0]))[0].tolist() == [1]


def test_olla_offsets_match_single_lookups():
    olla = OuterLoopLA(RadioFidelity(olla=True, olla_cell_prior=True))
    olla.offset_db.update({(0, 1): 3.0, (0, 2): 5.0, (1, 0): -1.0})
    flat = olla.offsets(3, 3)
    assert flat == [olla.offset(c, u) for c in range(3) for u in range(3)]
    assert flat[0] == 4.0 and flat[6] == 0.0


def test_step1b_switch_validation():
    with pytest.raises(ValueError):
        RadioFidelity(rank_adaptation='magic')
    with pytest.raises(ValueError):
        RadioFidelity(indoor_speed_kmh=float('nan'))
    assert RadioFidelity(indoor_speed_kmh=3.0).indoor_speed_kmh == 3.0


def test_realistic_preset_is_step1_plus_step1b():
    from dataclasses import replace
    f = RadioFidelity.realistic()
    assert f == replace(RadioFidelity.step1(), csi_reuse_last_report=True, rank_adaptation='cqi_olla',
                        indoor_speed_kmh=3.0, olla_scheduler_rates=True)
    assert not RadioFidelity.step1().csi_reuse_last_report


def test_chase_combining_adds_prior_sinr_before_bler():
    """A retransmission's BLER uses prior attempts' SINR + this attempt's (Chase combining)."""
    allocation, candidates, csi, true = base.setup_two_users()
    plan = base.make_plan(allocation, candidates, csi)
    actual = cp.decode_frozen_plan(plan, current_h_freq=true, physical_tti=1)
    first_out = {}
    first = cp.finalize_causal_whole_grant_links(
        plan=plan, outcome=actual, config=base.CFG, link_blocks_factory=base.fake_blocks,
        actual_sinr_out=first_out)
    assert set(first_out) == {0, 1}
    retry_out = {}
    combined = cp.finalize_causal_whole_grant_links(
        plan=plan, outcome=actual, config=base.CFG, link_blocks_factory=base.fake_blocks,
        forced_mcs_by_candidate={0: first[0].mcs_index},
        prior_actual_sinr_by_candidate={0: first_out[0]}, actual_sinr_out=retry_out)
    assert torch.allclose(retry_out[0], 2 * first_out[0]) and torch.equal(retry_out[1], first_out[1])
    assert combined[0].tbler < first[0].tbler            # more SINR at the same MCS -> fewer errors
    assert combined[1].tbler == first[1].tbler
    with pytest.raises(ValueError, match='same RE grid'):
        cp.finalize_causal_whole_grant_links(
            plan=plan, outcome=actual, config=base.CFG, link_blocks_factory=base.fake_blocks,
            prior_actual_sinr_by_candidate={0: first_out[0][:, :1]})
