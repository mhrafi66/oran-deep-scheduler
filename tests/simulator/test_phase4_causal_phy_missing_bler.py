"""Sionna 2.0.1 missing-BLER-table parity regression, CPU only."""
import pytest
import torch
from oran_scheduler.simulator.phase4_causal_phy import _validate_phy_tbler


@pytest.mark.parametrize('bad_tbler', [float('inf'), float('-inf')])
def test_sionna_missing_bler_row_is_deterministic_nack(bad_tbler):
    with pytest.warns(RuntimeWarning, match='no row'):
        result = _validate_phy_tbler(
            torch.tensor([bad_tbler, .2], dtype=torch.float32),
            torch.tensor([float('inf'), .1], dtype=torch.float32),
        )
    torch.testing.assert_close(result, torch.tensor([1., .2]))


@pytest.mark.parametrize('err,bler', [
    (float('nan'), .2), (float('inf'), .2), (float('-inf'), .2),
    (-.01, .2), (1.01, .2), (0.5, float('nan')),
    (float('inf'), float('-inf')),
])
def test_invalid_phy_probability_still_fails(err,bler):
    with pytest.raises(RuntimeError):
        _validate_phy_tbler(torch.tensor([err]), torch.tensor([bler]))


def test_synthetic_fake_phy_without_bler_preserves_finite_probability():
    out = _validate_phy_tbler(torch.tensor([.01, .75]), None)
    torch.testing.assert_close(out, torch.tensor([.01,.75]))


def test_actual_link_finalization_marks_missing_curve_failed_without_fake_success():
    # An unsupported ILLA choice remains an explicit failed TB. The final
    # strict WholeGrantLink dataclass receives a finite probability of one.
    from types import SimpleNamespace
    from oran_scheduler.simulator.phase4_causal_phy import (
        FrozenRBG, FrozenTransmitPlan, ActualGrantSINR,
        finalize_causal_whole_grant_links,
    )
    band = FrozenRBG(
        rbg_index=0, candidate_positions=(0,), physical_ues=(0,),
        layer_ue_position=torch.tensor([0], dtype=torch.long),
        precoder=torch.ones(1, 1, dtype=torch.complex64),
        predicted_sinr=torch.ones(1, 12, 1), alpha=.05,
    )
    plan = FrozenTransmitPlan(
        report_tti=0, decision_tti=0, candidate_ues=(0,),
        num_rbgs=18, subcarriers_per_rbg=12,
        serving_cell_index=0, batch_index=0, tx_power_w=.1,
        noise_power_w=.01, reported_interference_w=0.,
        num_rx_ant=1, num_tx_ant=1, bands=(band,),
    )
    outcome = ActualGrantSINR((torch.ones(1, 12, 1),))

    def factory(_config):
        def illa(**kw):
            # Deliberate unsupported row from Sionna's downlink Table 2.
            return torch.tensor([[0]], dtype=torch.long), None
        def phy(**kw):
            assert int(kw['mcs_index'][0, 0]) == 0
            return None, None, None, torch.tensor([[float('-inf')]]), torch.tensor([[float('inf')]])
        return phy, illa

    with pytest.warns(RuntimeWarning, match='no row'):
        links = finalize_causal_whole_grant_links(
            plan=plan, outcome=outcome,
            config=SimpleNamespace(num_slot_ofdm_symbols=14,mcs_table_index=2,mcs_category=1),
            link_blocks_factory=factory,
        )
    assert links[0].mcs_index == 0
    assert links[0].tbler == 1.0
