"""Stateless common random numbers keyed by physical event, never call order."""
from hashlib import blake2b
import json


def event_seed(seed: int, *key: str | int) -> int:
    if type(seed) is not int or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    if any(type(x) not in (str, int) for x in key):
        raise TypeError('Event keys must be stable strings/integers')
    payload = json.dumps([seed, *key], ensure_ascii=True, separators=(',', ':')).encode()
    # The personalisation tag is part of every random stream: changing it changes all results.
    return int.from_bytes(blake2b(payload, digest_size=8, person=b'oran-phase4-v2').digest(), 'big')


def event_uniform(seed: int, *key: str | int) -> float:
    # 53-bit dyadic uniform in [0,1), identical across Python processes.
    return (event_seed(seed, *key) >> 11) / (1 << 53)
