"""GPU checks for the temporal-radio speed paths (persistent channels, Gram SVD).

These need CUDA and Sionna; they are skipped elsewhere.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA + Sionna')


def _radio(**kw):
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    protocol = TemporalProtocol(active_cells=2, users=4, injection=6)
    return TemporalRadio(protocol, 27111901, 'cuda:0', **kw)


def test_persistent_channels_are_bitwise_identical_to_rebuilding():
    fast, slow = _radio(), _radio(persistent_channels=False)
    for t in (0, 3, 7):
        for u in range(fast.count):
            a, tau = fast._cir(u, t)
            b, sigma = slow._cir(u, t)
            assert torch.equal(a, b) and torch.equal(tau, sigma)


def test_gram_svd_matches_full_svd():
    from oran_scheduler.phy.csi import top2_svd_via_gram
    g = torch.Generator(device='cuda').manual_seed(7)
    h = torch.randn((3, 18, 4, 192), dtype=torch.complex64, device='cuda', generator=g) * 1e-6
    u, s, vh = top2_svd_via_gram(h)
    U, S, VH = torch.linalg.svd(h, full_matrices=False)
    assert torch.allclose(s, S[..., :2], rtol=1e-4)
    # Same subspace up to a per-mode phase.
    assert torch.allclose((VH[..., :2, :].conj() * vh).sum(-1).abs(), torch.ones_like(s), atol=1e-4)
    assert torch.allclose(u.mH @ h, s[..., None] * vh, atol=1e-4 * float(h.abs().max()))


def test_cell_batching_slices_one_ue_per_query():
    radio = _radio(channel_batching='cell', batch_ues=4)
    a, tau = radio._cir(5, 2)
    assert a.shape[1] == 1 and tau.shape[1] == 1
    again, _ = radio._cir(5, 2)
    assert torch.equal(a, again)
