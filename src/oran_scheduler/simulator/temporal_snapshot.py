"""Decision-boundary state. Sionna objects and live simulator callbacks never travel."""
import copy
import random
from collections import deque
from dataclasses import asdict
from enum import Enum
from pathlib import Path
import hashlib
import io
import os
import sys
import tempfile

import torch
from oran_scheduler.utils.physical_rng import capture_rng, restore_rng, runtime_rng_contract

# The world constructor owns these bindings. All other cell fields (including
# delayed private outcomes) must be branched together, within the SAME scenario.
_BINDINGS = {'grants', 'config', 'link_provider', 'radio_provider'}
_RADIO = ('report_seed', 'report_key', 'report', 'rates', 'valid')


def boundary(world):
    if world.net._poisoned or world.net._clock is None or world.net._clock >= world.p.total:
        raise ValueError('Expected an open, consistent physical decision boundary')
    if any(c.world.packet_world._scenario_conditioner is not None for c in world.net.cells.values()):
        raise ValueError('Public-prefix conditioning must be finished before snapshot')
    state = dict(clock=world.net._clock, pf=world.pf,
                 radio={k: getattr(world.radio, k) for k in _RADIO},
                 cells={c: {k: v for k, v in vars(local.world).items() if k not in _BINDINGS}
                        for c, local in world.net.cells.items()})
    return copy.deepcopy(state)


def rewind(world, state):
    if set(state['cells']) != set(world.net.cells) or not 0 <= state['clock'] < world.p.total:
        raise ValueError('Invalid physical boundary')
    data = copy.deepcopy(state)
    for c, values in data['cells'].items():
        target = world.net.cells[c].world
        if set(values) != set(vars(target)) - _BINDINGS:
            raise ValueError('Physical cell schema mismatch')
        vars(target).update(values)
    world.net._clock = data['clock']
    world.net._poisoned = False
    world.pf = data['pf']
    vars(world.radio).update(data['radio'])
    # Absolute-time CIR is derived from layout, receiver ID and TTI. It is
    # safe to retain the bounded cache within one immutable radio geometry.


def _legal_type(name):
    module, _, cls = name.rpartition('.')
    if not module.startswith(('oran_scheduler.simulator.', 'oran_scheduler.rl.', 'oran_scheduler.csi.','oran_scheduler.phy.', 'oran_scheduler.schedulers.')):
        raise ValueError(f'Unexpected physical checkpoint type {name}')
    obj = getattr(sys.modules.get(module), cls, None)
    if not isinstance(obj, type) or obj.__module__ != module:
        raise ValueError(f'Unknown physical checkpoint type {name}')
    return obj


def pack(x):
    if isinstance(x, Enum):
        return ('enum', type(x).__module__ + '.' + type(x).__name__, x.name)
    if x is None or type(x) in (int, float, bool, str, bytes):
        return ('value', x)
    if isinstance(x, torch.Tensor):
        return ('tensor', str(x.device), x.detach().cpu())
    if isinstance(x, random.Random):
        return ('random', x.getstate())
    if type(x) is dict:
        return ('dict', [(pack(k), pack(v)) for k,v in x.items()])
    if type(x) in (list, tuple, set, frozenset, deque):
        return (type(x).__name__, [pack(v) for v in x], x.maxlen if type(x) is deque else None)
    name = type(x).__module__ + '.' + type(x).__name__
    _legal_type(name)
    attrs = vars(x) if hasattr(x, '__dict__') else {k: getattr(x,k) for k in x.__dataclass_fields__}
    return ('object', name, pack(attrs))


def unpack(x):
    tag = x[0]
    if tag == 'value': return x[1]
    if tag == 'tensor': return x[2].to(x[1])
    if tag == 'random':
        rng = random.Random(0)
        rng.setstate(x[1])
        return rng
    if tag == 'enum': return _legal_type(x[1])[x[2]]
    if tag == 'dict': return {unpack(k): unpack(v) for k,v in x[1]}
    if tag == 'deque': return deque(map(unpack, x[1]), maxlen=x[2])
    if tag in ('list','tuple','set','frozenset'):
        return {'list':list,'tuple':tuple,'set':set,'frozenset':frozenset}[tag](map(unpack,x[1]))
    if tag != 'object': raise ValueError('Unknown checkpoint value')
    obj = object.__new__(_legal_type(x[1]))
    for k,v in unpack(x[2]).items(): object.__setattr__(obj,k,v)
    return obj


def binding(world, source):
    from oran_scheduler.rl.portfolio.checkpoint_v2 import runtime_contract
    return dict(numerical_runtime=runtime_contract(),schema=1, source=source, protocol=asdict(world.p), layout=world.radio.layout_seed,channel=world.radio.seed,
                traffic=world.seed, device=str(world.device), torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(world.device) if
                torch.device(world.device).type=='cuda' else None, 
                rng=runtime_rng_contract(), duals=world.price_identity)


def save_block(path, world, source, metrics):
    if world.hypothetical: raise ValueError('Operational checkpoints require a live world')
    path = Path(path)
    state = dict(binding=binding(world,source), boundary=pack(boundary(world)), rng=capture_rng(), metrics=metrics)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            # First 64 bytes bind the entire payload, including clock and ledger.
            f.write(b'0'*64)
            with tempfile.TemporaryFile() as buf:
                torch.save(state,buf)
                buf.seek(0)
                digest=hashlib.sha256()
                while chunk:=buf.read(1<<20):
                    digest.update(chunk)
                    f.write(chunk)
            f.seek(0)
            f.write(digest.hexdigest().encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def load_block(path, world, source):
    if world.hypothetical: raise ValueError('Operational checkpoints cannot initialize planner worlds')
    with Path(path).open('rb') as f:
        claimed=f.read(64)
        payload=f.read()
    if hashlib.sha256(payload).hexdigest().encode() != claimed:
        raise ValueError('Physical checkpoint checksum mismatch')
    data=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
    if data['binding'] != binding(world,source):
        raise ValueError('Physical checkpoint source/runtime/protocol/seed/duals mismatch')
    state=unpack(data['boundary'])
    rewind(world,state)
    restore_rng(data['rng'])
    return data['metrics']
