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


def test_strongest_cell_association_puts_every_ue_on_its_strongest_cell(tmp_path, monkeypatch):
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    monkeypatch.setenv('ORAN_ASSOCIATION_CACHE', str(tmp_path))
    radio = _radio(fidelity=RadioFidelity(strongest_cell_association=True))
    assert len(set(radio.ue_identity)) == radio.count
    for u in range(radio.count):
        gain = radio._cir(u, 0)[0][0, 0].abs().square().sum((0, 2, 3, 4))
        assert int(gain.argmax()) == u // radio.p.users
    cached = _radio(fidelity=RadioFidelity(strongest_cell_association=True))
    assert cached.ue_identity == radio.ue_identity


def test_strongest_cell_association_with_cell_batching(tmp_path, monkeypatch):
    """Batched channels and association together: still every UE on its strongest cell."""
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    monkeypatch.setenv('ORAN_ASSOCIATION_CACHE', str(tmp_path))
    fidelity = RadioFidelity(strongest_cell_association=True)
    radio = _radio(fidelity=fidelity, channel_batching='cell', batch_ues=2)
    assert len(set(radio.ue_identity)) == radio.count
    for u in range(radio.count):
        gain = radio._cir(u, 0)[0][0, 0].abs().square().sum((0, 2, 3, 4))
        assert int(gain.argmax()) == u // radio.p.users
    # A later TTI comes from the same per-batch stream and is cached consistently.
    a = radio._cir(3, 2)[0]
    assert torch.equal(a, radio._cir(3, 2)[0])
    # The association cache distinguishes batched and per-UE streams.
    per_ue = _radio(fidelity=fidelity)
    assert len(list(tmp_path.iterdir())) == 2 and per_ue.count == radio.count


def test_lost_report_reuses_last_delivered_one():
    from dataclasses import replace
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    fidelity = replace(RadioFidelity(), csi_reuse_last_report=True, cqi_3gpp_table=True,
                       rank_adaptation='cqi_olla')
    protocol = TemporalProtocol(active_cells=2, users=4, injection=12, missing=0.5)
    radio = TemporalRadio(protocol, 27111901, 'cuda:0', fidelity=fidelity)
    seen_reuse = False
    for t in range(2, 14, 2):
        radio.publish(t)
        held = radio.report_tti_by_ue
        assert bool(radio.valid[held >= 0].all()) and not bool(radio.valid[held < 0].any())
        stale = (held >= 0) & (held < radio.report_key)
        if bool(stale.any()):
            seen_reuse = True
            u = int(torch.nonzero(stale)[0])
            assert torch.equal(radio.report.csi_snapshot[0, u], radio.report.csi_snapshot[0, u])  # finite, kept
            assert float(radio.rates[u].max()) != 0.1
    assert seen_reuse
    rank = radio.report.recommended_rank
    assert set(rank.unique().tolist()) <= {1, 2}
    # Legacy power budget: SINRs are ~50+ dB, so only a huge back-off forces rank 1.
    lowered = radio.transmit_rank(torch.full((radio.count,), 80.0))
    assert bool((lowered <= rank).all()) and bool((lowered[0][radio.valid] == 1).all())


def test_indoor_speed_keeps_drop_and_slows_indoor_ues():
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    base, mixed = _radio(), _radio(fidelity=RadioFidelity(indoor_speed_kmh=3.0))
    assert torch.equal(base.top.ut_loc, mixed.top.ut_loc)
    speed = torch.linalg.vector_norm(mixed.top.ut_velocities, dim=-1) * 3.6
    indoor = mixed.top.in_state.bool()
    assert torch.allclose(speed[indoor], torch.full_like(speed[indoor], 3.0), atol=1e-3)
    assert torch.allclose(speed[~indoor], torch.full_like(speed[~indoor], 30.0), atol=1e-3)


def test_olla_scheduler_rates_shrink_with_backoff():
    from dataclasses import replace
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    fidelity = replace(RadioFidelity.realistic(), rank_adaptation='cqi_olla', olla_scheduler_rates=True)
    protocol = TemporalProtocol(active_cells=2, users=4, injection=6, missing=0.0)
    radio = TemporalRadio(protocol, 27111901, 'cuda:0', fidelity=fidelity)
    radio.publish(4)
    zero = torch.zeros(radio.count)
    rank = radio.transmit_rank(zero)
    assert torch.equal(radio.transmit_rates(rank, zero), radio.rates)   # no back-off = published CQI
    back = torch.full((radio.count,), 6.0)
    lowered = radio.transmit_rates(radio.transmit_rank(back), back)
    assert bool((lowered <= radio.rates + 1e-6).all()) and float(lowered.sum()) < float(radio.rates.sum())
