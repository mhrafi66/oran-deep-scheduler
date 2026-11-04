"""Round-5 deterministic seed names and pre-allocation channel memory budget.

Seed derivation does not advance RNGs or expose latent future samples to actors.
This is provenance infrastructure; it does not yet replace every old Python
sequential random draw with action-keyed common random numbers.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import blake2b
from math import prod


@dataclass(frozen=True)
class Phase4SeedPlan:
    root_seed: int
    experiment_version: str = 'phase4-v1'

    def __post_init__(self):
        if type(self.root_seed) is not int or not 0 <= self.root_seed < 2**63:
            raise ValueError('root_seed must be a nonnegative 63-bit integer')
        if not self.experiment_version or not isinstance(self.experiment_version,str):
            raise ValueError('Require a nonempty experiment version')

    def seed(self, *, stream: str, world: int = 0, tti: int = 0,
             identity: int = 0) -> int:
        if stream not in ('topology','channel','traffic','report','policy','decode','teacher'):
            raise ValueError('Unknown RNG domain')
        if any(type(k) is not int or k < 0 for k in (world,tti,identity)):
            raise ValueError('RNG identity fields must be nonnegative integers')
        data = '\x1f'.join(map(str,(self.experiment_version,self.root_seed,
                                     stream,world,tti,identity))).encode('utf-8')
        return int.from_bytes(blake2b(data,digest_size=8,person=b'ORAN-P4-v1').digest(),'big') % (2**63)


def estimate_channel_bytes(*, batch: int, users: int, rx_ports: int,
                           cells: int, tx_ports: int, ofdm_symbols: int,
                           subcarriers: int, complex_bytes: int = 8) -> int:
    values=(batch,users,rx_ports,cells,tx_ports,ofdm_symbols,subcarriers,complex_bytes)
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError('All channel dimensions must be positive integers')
    return prod(values)


def assert_microbatch_fits(*, estimated_channel_bytes: int, available_gpu_bytes: int,
                           max_fraction: float = 0.25) -> None:
    if (type(estimated_channel_bytes) is not int or estimated_channel_bytes < 1 or
        type(available_gpu_bytes) is not int or available_gpu_bytes < 1 or
        not 0.0 < max_fraction < 1.0):
        raise ValueError('Invalid channel memory-budget inputs')
    if estimated_channel_bytes > int(available_gpu_bytes * max_fraction):
        raise MemoryError('Requested channel shape exceeds configured GPU memory budget; microbatch')
