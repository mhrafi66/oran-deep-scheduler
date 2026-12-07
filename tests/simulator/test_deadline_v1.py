"""deadline_v1 traffic (docs/EVALUATION_SPEC_DEADLINE_TRAFFIC.md) and the M-LWDF weights."""
from math import log
from types import SimpleNamespace

import pytest

from oran_scheduler.simulator.phase4_temporal_protocol import (
    FLOW_TYPES, TemporalProtocol, XR_MEAN_BYTES, truncated_gaussian, voip_arrival_at, xr_frame)
from oran_scheduler.schedulers.mlwdf import mlwdf_weights, weighted_history


def proto(xr, users=20, injection=2000):
    return TemporalProtocol(active_cells=3, users=users, injection=injection, deadline=512,
                            traffic='deadline_v1', xr_ues=xr)


def test_composition_is_nested_across_load_points():
    names = {n: [proto(n).flow_type(u).name for u in range(20)] for n in (2, 4, 6, 8)}
    assert names[2][:8] == ['dc_5qi82'] * 4 + ['voip'] * 4
    for n in (2, 4, 6, 8):
        assert names[n].count('xr_cg') == n
        assert names[n].count('ftp3') == names[n].count('full_buffer') == (12 - n) // 2
    # A larger load only turns best-effort UEs into XR UEs.
    for small, big in ((2, 4), (4, 6), (6, 8)):
        for u in range(20):
            if names[big][u] != 'xr_cg':
                assert names[small][u] == names[big][u]
    p = proto(4)
    assert [p.deadline_for(u) for u in (0, 4, 8, 12)] == [18, 160, 30, 512]
    with pytest.raises(ValueError):
        proto(13)


def test_offered_traffic_matches_the_standards():
    p = proto(4)
    rate, frames, sizes, voip, dc = 0, {}, [], [], 0
    for t in range(2000):
        for c, offers in p.arrivals(5, t).items():
            for e in offers:
                kind = p.flow_type(e.ue_index).name
                if kind == 'xr_cg':
                    rate += e.size_bytes
                    sizes.append(e.size_bytes)
                    frames.setdefault((c, e.ue_index), []).append(t)
                elif kind == 'voip':
                    voip.append(e.size_bytes)
                elif kind == 'dc_5qi82':
                    dc += 1
                    assert e.size_bytes == 255
    seconds = 2000 * 0.5e-3
    assert 8 * rate / seconds / 1e6 / (3 * 4) == pytest.approx(8.0, rel=.03)       # 8 Mbps per XR UE
    assert all(len(v) in (59, 60, 61) for v in frames.values())                       # 60 fps
    assert min(sizes) >= .5 * XR_MEAN_BYTES - 1 and max(sizes) <= 1.5 * XR_MEAN_BYTES + 1
    gaps = [b - a for v in frames.values() for a, b in zip(v, v[1:])]
    assert min(gaps) >= 33 - 17 and max(gaps) <= 34 + 17                            # +-4 ms jitter each side
    assert set(voip) <= {40, 15}
    assert dc / seconds / (3 * 4) == pytest.approx(500, rel=.05)                      # one per 2 ms


def test_arrivals_are_deterministic_and_match_frame_draws():
    p = proto(2)
    assert p.arrivals(9, 123) == p.arrivals(9, 123)
    tti, size = xr_frame(9, 0, 8, 10)
    assert any(e.ue_index == 8 and e.size_bytes == size for e in p.arrivals(9, tti)[0])
    assert truncated_gaussian(0.0, 0, 1, -4, 4) == pytest.approx(-4, abs=1e-3)
    assert truncated_gaussian(0.5, 0, 1, -4, 4) == pytest.approx(0, abs=1e-9)
    assert sum(voip_arrival_at(9, 0, 4, t) > 0 for t in range(400)) <= 10                # at most one per 20 ms


def flow(ue, arrivals):
    pk = [SimpleNamespace(eligible_unsent_bytes=100, failed_original=False, arrival_tti=a) for a in arrivals]
    return SimpleNamespace(ue_index=ue, packets=pk)


def test_mlwdf_weights_and_ranking():
    p = proto(4)
    public = SimpleNamespace(flows=[flow(0, [90, 95]), flow(8, [99]), flow(12, [50])])
    w = mlwdf_weights(public, 100, p.flow_type, 20)
    # 5QI 82 UE: a = -ln(1e-4) / 9 ms, head-of-line packet waited 11 TTIs = 5.5 ms.
    assert w[0] == pytest.approx(-log(1e-4) / 9e-3 * 5.5e-3)
    assert w[8] == pytest.approx(-log(1e-2) / 15e-3 * 1e-3)
    assert w[12] == 1.0                     # best effort: plain PF
    assert w[1] == 0.0                      # deadline UE with an empty queue
    hist = weighted_history(SimpleNamespace(num_ues=20, averages=[2.0] * 20, floor=1.0), w)
    assert hist.averages[0] == pytest.approx(2.0 / w[0])
    assert hist.averages[1] == float('inf')
