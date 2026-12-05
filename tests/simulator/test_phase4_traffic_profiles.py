"""Traffic profiles of the temporal protocol (step 2): legacy is unchanged, new profiles are well formed."""
import pytest

from oran_scheduler.simulator.phase4_temporal_protocol import FLOW_TYPES, TemporalProtocol


def test_legacy_profile_is_unchanged():
    p = TemporalProtocol(active_cells=2, users=6)
    assert p.traffic == 'legacy'
    assert [p.deadline_for(u) for u in range(3)] == [8, 4, 2]
    assert [p.class_for(u) for u in range(3)] == [0, 1, 2]
    assert [p.five_qi_for(u) for u in range(3)] == [1, 2, 3]
    assert p.max_queue_for(0) is None and p.flow_type(0) is None
    first = p.arrivals(11, 0)
    assert all(len(v) == 6 and all(a.size_bytes == 128 for a in v) for v in first.values())


def test_qos_mix_rotates_flow_types_and_budgets():
    p = TemporalProtocol(active_cells=2, users=8, injection=50, deadline=512, traffic='qos_mix')
    names = [p.flow_type(u).name for u in range(4)]
    assert names == ['delay_critical', 'interactive', 'ftp3', 'full_buffer']
    assert [p.deadline_for(u) for u in range(4)] == [10, 40, 512, 512]
    assert [p.class_for(u) for u in range(4)] == [0, 1, 2, 2]
    sizes = {u: set() for u in range(8)}
    counts = {u: 0 for u in range(8)}
    for t in range(50):
        for offers in p.arrivals(5, t).values():
            for a in offers:
                sizes[a.ue_index].add(a.size_bytes)
                counts[a.ue_index] += 1
    for u in range(8):
        assert sizes[u] <= {p.flow_type(u).packet_bytes}
    assert counts[3] == counts[7] == 2 * 50          # full buffer: every TTI in both cells
    assert 0 < counts[0] < 100                         # delay-critical: Bernoulli 0.25


def test_nokia_train_is_half_full_buffer_half_ftp3():
    p = TemporalProtocol(users=20, deadline=512, traffic='nokia_train')
    kinds = [p.flow_type(u).name for u in range(20)]
    assert kinds.count('full_buffer') == kinds.count('ftp3') == 10
    assert FLOW_TYPES['ftp3'].packet_bytes == 1500 and FLOW_TYPES['ftp3'].arrival_probability == 0.25


def test_profile_needs_a_deadline_covering_every_budget():
    with pytest.raises(ValueError):
        TemporalProtocol(traffic='qos_mix', deadline=8)
    with pytest.raises(ValueError):
        TemporalProtocol(traffic='magic', deadline=512)
