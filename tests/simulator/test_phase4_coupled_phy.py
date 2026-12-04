"""Analytical scheduled-covariance tests with a single-stream 1-RX SINR stub.

The real Sionna/MRC integration is checked on CHPC separately.
"""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.simulator.phase4_causal_phy import (
    FrozenRBG, FrozenTransmitPlan,
)
from oran_scheduler.simulator.phase4_coupled_phy import (
    SilentCell, scheduled_interference_covariance, decode_coupled_frozen_plans,
)
from oran_scheduler.simulator import phase4_coupled_phy as coupled_mod


@pytest.fixture(autouse=True)
def single_rx_analytical_sinr(monkeypatch):
    def calc(h, w, power, noise, covariance):
        assert h.shape[-3:-1] == (1, 1) and w.shape[-1] == 1
        projected = torch.einsum("sfirt,tl->sfirl", h, w)[..., 0, 0, 0]
        interference = covariance[..., 0, 0, 0].real if covariance is not None else 0.
        return (power * projected.abs().square() / (noise + interference)).unsqueeze(-1)
    monkeypatch.setattr(coupled_mod, "_receive_sinr", calc)


def make_plan(cell, ue, beam=None, rbg=0, tti=0, p=1.0):
    if beam is None:
        beam = torch.tensor([[1.]], dtype=torch.complex64)
    band = FrozenRBG(
        rbg_index=rbg, candidate_positions=(0,), physical_ues=(ue,),
        layer_ue_position=torch.tensor([0], dtype=torch.long),
        precoder=beam, predicted_sinr=torch.ones(1, 1, 1), alpha=0.1,
    )
    return FrozenTransmitPlan(
        report_tti=0, decision_tti=tti, candidate_ues=(ue,),
        num_rbgs=18, subcarriers_per_rbg=1, serving_cell_index=cell,
        batch_index=0, tx_power_w=p, noise_power_w=0.1,
        reported_interference_w=0., num_rx_ant=1,
        num_tx_ant=beam.shape[0], bands=(band,),
    )


def channel(tx=1):
    h = torch.zeros((1, 2, 1, 2, tx, 1, 18), dtype=torch.complex64)
    h[0, 0, 0, 0, 0, 0] = 2.
    h[0, 0, 0, 1, 0, 0] = 4.
    h[0, 1, 0, 1, 0, 0] = 3.
    h[0, 1, 0, 0, 0, 0] = 5.
    if tx == 2:
        h[0, 0, 0, 1, 1, 0] = 0.2
        h[0, 1, 0, 1, 1, 0] = 3.
        h[0, 0, 0, 0, 1, 0] = .5
    return h


def test_muting_neighbor_removes_all_its_interference():
    h = channel()
    a, b = make_plan(0, 0), make_plan(1, 1)
    coupled = decode_coupled_frozen_plans(transmissions={0:a, 1:b}, current_h_freq=h, physical_tti=0)
    muted = decode_coupled_frozen_plans(transmissions={0:a, 1:SilentCell(1, 0)}, current_h_freq=h, physical_tti=0)
    # Desired power = |2|^2=4, interference = |4|^2=16, noise=.1.
    assert coupled[0].band_sinrs[0].item() == pytest.approx(4. / 16.1, rel=1e-5)
    assert muted[0].band_sinrs[0].item() == pytest.approx(4. / .1, rel=1e-5)
    assert muted[0].band_sinrs[0].item() > coupled[0].band_sinrs[0].item()
    assert 1 not in muted


def test_beam_direction_and_subcarrier_activity_change_victim():
    h = channel(tx=2)
    a = make_plan(0, 0, beam=torch.tensor([[1.], [0.]], dtype=torch.complex64))
    b0 = make_plan(1, 1, beam=torch.tensor([[1.], [0.]], dtype=torch.complex64))
    b1 = make_plan(1, 1, beam=torch.tensor([[0.], [1.]], dtype=torch.complex64))
    v0 = decode_coupled_frozen_plans(transmissions={0:a, 1:b0}, current_h_freq=h, physical_tti=0)
    v1 = decode_coupled_frozen_plans(transmissions={0:a, 1:b1}, current_h_freq=h, physical_tti=0)
    assert v1[0].band_sinrs[0].item() > v0[0].band_sinrs[0].item()
    b_other_band = replace(b0, bands=(replace(b0.bands[0], rbg_index=1),))
    v_no_collision = decode_coupled_frozen_plans(
        transmissions={0:a, 1:b_other_band}, current_h_freq=h, physical_tti=0)
    assert v_no_collision[0].band_sinrs[0].item() == pytest.approx(40., rel=1e-5)


def test_cell_iteration_order_and_plan_dict_order_are_invariant():
    h = channel()
    a, b = make_plan(0, 0), make_plan(1, 1)
    fwd = decode_coupled_frozen_plans(transmissions={0:a, 1:b}, current_h_freq=h, physical_tti=0)
    rev = decode_coupled_frozen_plans(transmissions={1:b, 0:a}, current_h_freq=h, physical_tti=0)
    for c in (0, 1):
        assert torch.equal(fwd[c].band_sinrs[0], rev[c].band_sinrs[0])


def test_complex_covariance_hermitian_psd_and_zero_when_silent():
    h = channel(tx=2)[0, :, :, :, :, :, :1].permute(0, 4, 5, 2, 1, 3).contiguous()
    p0 = make_plan(0, 0, beam=torch.tensor([[1.], [0.]], dtype=torch.complex64))
    p1 = make_plan(1, 1, beam=torch.tensor([[.6+0j], [.8j]], dtype=torch.complex64))
    c = scheduled_interference_covariance(
        all_bs_channel=h, serving_cell_index=0, rbg_index=0, transmissions={0:p0, 1:p1})
    assert torch.allclose(c, c.mH, atol=1e-7)
    assert (torch.linalg.eigvalsh(c).real >= -1e-7).all()
    z = scheduled_interference_covariance(
        all_bs_channel=h, serving_cell_index=0, rbg_index=0,
        transmissions={0:p0, 1:SilentCell(1, 0)})
    assert torch.count_nonzero(z) == 0


def test_missing_cells_tti_and_stale_hidden_shape_fail_closed():
    h = channel()
    a, b = make_plan(0, 0), make_plan(1, 1)
    with pytest.raises(ValueError, match='Every BS'):
        decode_coupled_frozen_plans(transmissions={0:a}, current_h_freq=h, physical_tti=0)
    with pytest.raises(ValueError, match='Mixed cell/TTI'):
        decode_coupled_frozen_plans(transmissions={0:a, 1:replace(b, decision_tti=1)},
                                    current_h_freq=h, physical_tti=0)
    with pytest.raises(ValueError, match='geometry'):
        decode_coupled_frozen_plans(transmissions={0:a, 1:b},
                                    current_h_freq=h[..., :-1], physical_tti=0)


def test_full_21_cell_transmission_manifest_requires_explicit_silence():
    h = torch.zeros((1, 2, 1, 21, 1, 1, 18), dtype=torch.complex64)
    h[0, 0, 0, 0, 0, 0] = 2.
    h[0, 0, 0, 1, 0, 0] = 4.
    h[0, 1, 0, 1, 0, 0] = 3.
    h[0, 1, 0, 0, 0, 0] = 5.
    all_plans = {i: SilentCell(i, 0) for i in range(21)}
    all_plans[0] = make_plan(0, 0)
    all_plans[1] = make_plan(1, 1)
    r = decode_coupled_frozen_plans(
        transmissions=all_plans, current_h_freq=h, physical_tti=0)
    assert set(r) == {0, 1}
    assert r[0].band_sinrs[0].item() == pytest.approx(4./16.1, rel=1e-5)
    del all_plans[7]
    with pytest.raises(ValueError, match='Every BS'):
        decode_coupled_frozen_plans(
            transmissions=all_plans, current_h_freq=h, physical_tti=0)


def test_two_receive_antennas_two_streams_match_hwwh_reference():
    h = torch.zeros((1,1,1,2,2,2),dtype=torch.complex64)
    H = torch.tensor([[1+1j, 2+0j], [0.5j, 3-1j]],dtype=torch.complex64)
    h[0,0,0,1] = H
    a = make_plan(0, 0,beam=torch.tensor([[1.], [0.]],dtype=torch.complex64))
    b = make_plan(1, 1, beam=torch.eye(2, dtype=torch.complex64),p=4.)
    cov = scheduled_interference_covariance(
        all_bs_channel=h, serving_cell_index=0, rbg_index=0,
        transmissions={0:a, 1:b},
    )
    expected = (4./2.) * (H @ H.mH)
    assert torch.allclose(cov[0,0,0], expected, atol=1e-6)
    assert torch.allclose(cov[0,0,0], cov[0,0,0].mH, atol=1e-6)


def test_all_21_simultaneously_active_cell_beams_cause_interference():
    h = torch.ones((1,21,1,21,1,1,18), dtype=torch.complex64)
    for cell in range(21):
        h[0,cell,0,cell,0,0,:] = 2.
    active = {cell: make_plan(cell, cell) for cell in range(21)}
    out = decode_coupled_frozen_plans(
        transmissions=active, current_h_freq=h, physical_tti=0)
    assert len(out) == 21
    for cell in range(21):
        assert out[cell].band_sinrs[0].item() == pytest.approx(4./(20.+.1), rel=1e-5)
    muted = dict(active)
    muted[20] = SilentCell(20, 0)
    quieter = decode_coupled_frozen_plans(
        transmissions=muted, current_h_freq=h, physical_tti=0)
    assert quieter[0].band_sinrs[0].item() == pytest.approx(4./(19.+.1), rel=1e-5)


def test_streamed_chunked_receiver_equals_dense_with_neighbor():
    h=channel().repeat_interleave(3,dim=-1)
    class Slice:
        tti=0
        ndim=7
        frequency_chunk=2
        shape=h.shape
        def read(self,b,ues,left,right):
            return h[b,list(ues),:,:,:,:,left:right].permute(0,4,5,2,1,3)
    plans={i:replace(make_plan(i,i),subcarriers_per_rbg=3) for i in range(2)}
    dense=decode_coupled_frozen_plans(transmissions=plans,current_h_freq=h,physical_tti=0)
    chunk=decode_coupled_frozen_plans(transmissions=plans,current_h_freq=Slice(),physical_tti=0)
    for i in plans:torch.testing.assert_close(dense[i].band_sinrs[0],chunk[i].band_sinrs[0])
    with pytest.raises(ValueError,match='stale'):
        decode_coupled_frozen_plans(transmissions=plans,current_h_freq=Slice(),physical_tti=1)


def test_batched_interference_equals_loop_with_mixed_layers_and_background():
    """Vectorized neighbour sum = reference loop, incl. silent, background and 1/2-layer beams."""
    from oran_scheduler.simulator.phase4_coupled_phy import (
        BackgroundCell, scheduled_interference_covariance_batched)
    from types import SimpleNamespace
    g = torch.Generator().manual_seed(11)
    U, S, F, B, R, T = 3, 1, 4, 5, 2, 6
    h = torch.randn((U, S, F, B, R, T), dtype=torch.complex64, generator=g)

    # Minimal frozen plans: only the fields the interference sum reads.
    txs = {0: SilentCell(0, 0), 3: BackgroundCell(3, 0, 1.5), 4: SilentCell(4, 0)}
    for cell, layers, power in ((1, 1, 2.0), (2, 2, 0.7)):
        W = torch.randn((T, layers), dtype=torch.complex64, generator=g)
        p = object.__new__(FrozenTransmitPlan)
        object.__setattr__(p, 'serving_cell_index', cell)
        object.__setattr__(p, 'num_rbgs', 18)
        object.__setattr__(p, 'tx_power_w', power)
        object.__setattr__(p, 'bands', (SimpleNamespace(rbg_index=2, precoder=W),))
        txs[cell] = p
    for serving in range(B):
        ref = scheduled_interference_covariance(all_bs_channel=h, serving_cell_index=serving, rbg_index=2,
                                                transmissions=txs)
        fast = scheduled_interference_covariance_batched(all_bs_channel=h, serving_cell_index=serving,
                                                         rbg_index=2, transmissions=txs)
        assert torch.allclose(ref, fast, rtol=1e-5, atol=1e-5 * float(ref.abs().max()))
    # An RBG nobody transmits on: only the background cell remains.
    quiet = scheduled_interference_covariance_batched(all_bs_channel=h, serving_cell_index=0, rbg_index=5,
                                                      transmissions=txs)
    hb = h[:, :, :, 3]
    assert torch.allclose(quiet, (1.5 / T) * hb @ hb.mH, atol=1e-5)
