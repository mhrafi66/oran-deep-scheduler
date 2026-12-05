"""UE mobility (step 2d): constant-velocity positions with wrap-around virtual base stations."""
import pytest
import torch

from oran_scheduler.simulator.phase4_mobility import topology_at, virtual_bs_locations
from oran_scheduler.simulator.topology import TopologyConfig, generate_topology, subset_topology_ues


@pytest.fixture(scope='module')
def top():
    return generate_topology(TopologyConfig(num_ut_per_sector=2, seed=1, ut_speed_kmh=30., device='cpu'))


def test_virtual_locations_reproduce_sionna_wraparound(top):
    virtual = virtual_bs_locations(top.grid.mirror_cell_loc, top.ut_loc)
    assert torch.equal(virtual, top.bs_virtual_loc.to(virtual.dtype))


def test_topology_at_zero_is_the_drop_and_moves_linearly(top):
    ues = torch.tensor([0, 5])
    sub = subset_topology_ues(topology=top, global_ue_indices=ues)
    same = topology_at(top, 0.0, ues)
    assert torch.equal(same.ut_loc, sub.ut_loc) and torch.equal(same.bs_virtual_loc, sub.bs_virtual_loc)
    later = topology_at(top, 2.0, ues)
    step = later.ut_loc - sub.ut_loc
    assert torch.allclose(step[..., :2], 2.0 * sub.ut_velocities[..., :2].to(step.dtype))
    assert torch.equal(step[..., 2], torch.zeros_like(step[..., 2]))
    assert torch.allclose(step[..., :2].norm(dim=-1), torch.full((1, 2), 2 * 30 / 3.6, dtype=step.dtype))


def test_far_walk_picks_mirror_images(top):
    # A UE walked ~1.5 layout widths away still sees each site at a distance below the wrap-around radius.
    ues = torch.tensor([0])
    far = topology_at(top, 200.0, ues)          # 30 km/h for 200 s = 1.67 km
    d = (far.bs_virtual_loc[0, :, 0, :2] - far.ut_loc[0, 0, :2]).norm(dim=-1)
    assert float(d.max()) < 3 * 200.0
    assert float(far.ut_loc[0, 0, :2].norm()) < 2.5 * 200.0      # wrapped back into the central layout


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA + Sionna')
def test_moving_channel_is_unchanged_until_first_move_then_continuous():
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    protocol = TemporalProtocol(active_cells=2, users=2, injection=4000, speed_kmh=30.)
    static = TemporalRadio(protocol, 27111901, 'cuda:0')
    moving = TemporalRadio(protocol, 27111901, 'cuda:0', fidelity=RadioFidelity(mobility_update_m=10.0))
    a, _ = static._cir(0, 100)                  # 0.4 m travelled: no move yet
    b, _ = moving._cir(0, 100)
    assert torch.equal(a, b)
    # 2,500 TTIs = 1.25 s = 10.4 m at 30 km/h: the model moves.
    a, _ = static._cir(0, 2500)
    b, _ = moving._cir(0, 2500)
    assert moving._moved_at[0] == 2500 and not torch.equal(a, b)
    pa, pb = a.abs().square().sum(), b.abs().square().sum()
    assert 0.25 < float(pb / pa) < 4.0           # same shadowing; only ~10 m of geometry changed


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA + Sionna')
def test_cell_batched_channels_move_by_batch():
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    from oran_scheduler.simulator.phase4_radio_fidelity import RadioFidelity
    protocol = TemporalProtocol(active_cells=2, users=2, injection=4000, speed_kmh=30.)
    static = TemporalRadio(protocol, 27111901, 'cuda:0', channel_batching='cell')
    moving = TemporalRadio(protocol, 27111901, 'cuda:0', channel_batching='cell',
                           fidelity=RadioFidelity(mobility_update_m=10.0))
    assert torch.equal(static._cir(0, 100)[0], moving._cir(0, 100)[0])
    a, b = static._cir(1, 2500)[0], moving._cir(1, 2500)[0]
    group = moving.ue_identity[1] // moving.batch_ues
    assert moving._moved_at[('group', group)] == 2500 and not torch.equal(a, b)
    assert 0.25 < float(b.abs().square().sum() / a.abs().square().sum()) < 4.0
