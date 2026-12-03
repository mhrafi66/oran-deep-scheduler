"""Numerical streams owned by the temporal simulator and the cohort boundary."""
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import hashlib
import inspect
from pathlib import Path
import random
import sys

import numpy as np
import torch

from .event_rng import event_seed

_in_physics = ContextVar('phase4_physical_seed_scope', default=False)


def sionna_device(device):
    d = torch.device(device)
    if d.type == 'cuda' and d.index is None:
        d = torch.device('cuda', torch.cuda.current_device())
    if d.type not in ('cpu', 'cuda') or (d.type == 'cpu' and d.index is not None):
        raise ValueError(f'Unsupported Sionna device {d}')
    return str(d)


def _config():
    from sionna.phy import config
    return config


def _devices():
    return ['cpu', *(f'cuda:{i}' for i in range(torch.cuda.device_count()))]


def _numpy_pack(v):
    if isinstance(v, np.ndarray):
        return {'ndarray': v.tolist(), 'dtype': v.dtype.str, 'shape': list(v.shape)}
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: _numpy_pack(x) for k, x in v.items()}
    return copy.deepcopy(v)


def _numpy_unpack(v):
    if isinstance(v, dict) and set(v) == {'ndarray', 'dtype', 'shape'}:
        return np.asarray(v['ndarray'], dtype=v['dtype']).reshape(v['shape'])
    if isinstance(v, dict):
        return {k: _numpy_unpack(x) for k, x in v.items()}
    return v


def _global_state():
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all(),
                numpy=(name, keys.tolist(), int(pos), int(gaussian), float(cached)))


def capture_rng():
    # Never import Sionna merely to examine a Torch-only process. During
    # physical training bootstrap has already materialized every public handle.
    phy = getattr(sys.modules.get('sionna.phy'), 'config', None)
    state = None
    if phy is not None:
        state = dict(seed=phy.seed, python=phy.py_rng.getstate(),
                     numpy=_numpy_pack(phy.np_rng.bit_generator.state),
                     torch={d: phy.torch_rng(d).get_state().clone() for d in _devices()})
    return dict(**_global_state(), sionna=state)


def restore_rng(state):
    phy_state = state['sionna']
    if (getattr(sys.modules.get('sionna.phy'), 'config', None) is not None) != (phy_state is not None):
        raise ValueError('Sionna initialization differs at restore boundary')
    if len(state['torch_cuda']) != torch.cuda.device_count():
        raise ValueError('CUDA topology changed on restore')
    if phy_state is not None:
        phy = _config()
        if set(phy_state['torch']) != set(_devices()):
            raise ValueError('Sionna generator device set changed')
        if phy.seed != phy_state['seed']:
            phy.seed = phy_state['seed']
        phy.py_rng.setstate(phy_state['python'])
        phy.np_rng.bit_generator.state = _numpy_unpack(phy_state['numpy'])
        for d, value in phy_state['torch'].items():
            phy.torch_rng(d).set_state(value.cpu())
    # Last because setting Sionna seed/handles may move the default generators.
    random.setstate(state['python'])
    name, keys, pos, gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state['torch_cpu'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in state['torch_cuda']])


def _seed_streams(phy, seed):
    # Do not replace a generator cached by a constructed Sionna channel/layer.
    # Cover both explicit handles and defaults used by kernels without a generator.
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    phy.py_rng.seed(seed)
    bitgen = phy.np_rng.bit_generator
    bitgen.state = type(bitgen)(seed).state
    for i, d in enumerate(_devices()):
        phy.torch_rng(d).manual_seed((seed + i) % 2**64)


def bootstrap(seed, architecture):
    if type(seed) is not int or seed < 0:
        raise ValueError('Bootstrap seed must be a nonnegative integer')
    if type(architecture) is not str or not architecture:
        raise ValueError('Architecture identifier must be a nonempty string')
    phy = _config()
    # Import / singleton construction and lazy allocation happen before model init.
    phy.seed = event_seed(seed, 'sionna-init') % (2**31-1)
    _seed_streams(phy, phy.seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    # Preserve exact initialization for R/S/W/X/P/T.
    # Give multi-character baselines a separate deterministic seed.
    model_seed = (seed + ord(architecture) if len(architecture) == 1 else
                  event_seed(seed, 'bootstrap-model', architecture))
    torch.manual_seed(model_seed)


def seed_channel(seed):
    phy = _config()
    if not _in_physics.get():
        phy.seed = seed
        torch.manual_seed(seed)
        return
    _seed_streams(phy, seed)


@contextmanager
def isolated_channel_rng(device, seed=None):
    sionna_device(device)
    _config()  # materialize before capture also for standalone radio use
    previous = capture_rng()
    token = _in_physics.set(True)
    try:
        if seed is not None:
            seed_channel(seed)
        yield
    finally:
        _in_physics.reset(token)
        restore_rng(previous)


def policy_generator(seed, arch, cell, physical_tti, device):
    return torch.Generator(device=device).manual_seed(
        event_seed(seed, 'temporal-policy', arch, cell, physical_tti))


def runtime_rng_contract():
    phy = getattr(sys.modules.get('sionna.phy'), 'config', None)
    if phy is None:
        return None
    path = Path(inspect.getfile(type(phy)))
    aliases = {}
    for d in _devices():
        default = (torch.default_generator if d == 'cpu' else
                   torch.cuda.default_generators[torch.device(d).index])
        aliases[d] = phy.torch_rng(d)._cdata == default._cdata
    return dict(config_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                numpy_bit_generator=type(phy.np_rng.bit_generator).__name__,
                torch_aliases_default=aliases, devices=_devices())
