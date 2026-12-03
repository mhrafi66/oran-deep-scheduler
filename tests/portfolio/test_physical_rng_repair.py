"""Exercise real Sionna handles and the next random variates on every visible device."""
import random
import numpy as np
import pytest
import torch
from sionna.phy import config
from oran_scheduler.utils.physical_rng import (
    bootstrap, capture_rng, isolated_channel_rng, policy_generator, restore_rng,
    runtime_rng_contract, seed_channel, sionna_device,
)
from oran_scheduler.utils.repro_trace import digest


def draws():
    return (random.randrange(2**32), np.random.random(3), config.py_rng.random(),
            config.np_rng.integers(0, 10**9, size=4),
            [(torch.rand(5, device=d), torch.rand(5, device=d, generator=config.torch_rng(d)))
             for d in config.available_devices])


def test_installed_generators_and_exact_next_draws(tmp_path):
    bootstrap(52, 'R')
    assert runtime_rng_contract()['devices'] == config.available_devices
    snapshot = capture_rng()
    torch.save(snapshot, tmp_path/'rng.pt')
    expected = digest(draws())
    draws()
    restore_rng(torch.load(tmp_path/'rng.pt', weights_only=True))
    assert digest(draws()) == expected
    bootstrap(52, 'R')
    assert digest(capture_rng()) == digest(snapshot)
    bootstrap(53, 'R')
    assert digest(capture_rng()) != digest(snapshot)


def test_nested_physical_scopes_restore_cached_handles_after_exception():
    bootstrap(208, 'R')
    before = digest(capture_rng())
    handles = [config.py_rng, config.np_rng, *(config.torch_rng(d) for d in config.available_devices)]
    with pytest.raises(ArithmeticError):
        with isolated_channel_rng('cpu', 7):
            first = digest(draws())
            middle = digest(capture_rng())
            with isolated_channel_rng('cpu', 9):
                assert digest(draws()) != first
            assert digest(capture_rng()) == middle
            seed_channel(7)
            assert digest(draws()) == first
            raise ArithmeticError()
    assert digest(capture_rng()) == before
    assert all(a is b for a,b in zip(handles, [config.py_rng,config.np_rng,
        *(config.torch_rng(d) for d in config.available_devices)]))


def test_event_keyed_actions_survive_unrelated_physical_queries():
    bootstrap(90, 'P')
    dev = config.device
    def sample(seed, cell, t):
        return torch.rand(32, generator=policy_generator(seed, 'P', cell, t, dev), device=dev)
    x = sample(444, 2, 6)
    with isolated_channel_rng(dev, 5):
        draws()
    assert torch.equal(x, sample(444, 2, 6))
    assert all(not torch.equal(x, sample(*args)) for args in [(445,2,6),(444,3,6),(444,2,7)])
    for d in config.available_devices:
        assert sionna_device(torch.device(d)) == d
    if torch.cuda.is_available():
        assert sionna_device('cuda') == f'cuda:{torch.cuda.current_device()}'
    with pytest.raises(ValueError):
        sionna_device('meta')


def test_real_receiver_shards_replay_after_cache_eviction_in_reverse_order():
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
    bootstrap(916, 'R')
    radio = TemporalRadio(TemporalProtocol(active_cells=1,users=2), 920, config.device)
    before = digest(capture_rng())
    first = {u:digest(radio._cir(u,1)) for u in (0,1)}
    radio.cache.clear()
    assert first == {u:digest(radio._cir(u,1)) for u in (1,0)}
    assert first[0] != first[1]
    assert digest(capture_rng()) == before
