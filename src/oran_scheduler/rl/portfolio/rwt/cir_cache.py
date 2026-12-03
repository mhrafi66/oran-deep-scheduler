"""Opt-in larger per-world CIR cache for R/W/T collection (ORAN_RT_CIR_CACHE; unset/12 = original behaviour).

TemporalRadio (a protected original file, unchanged) keeps an OrderedDict LRU of per-(receiver, TTI) CIRs and evicts
with ``if len(self.cache) > 12: self.cache.popitem(last=False)``. A cached CIR is bitwise equal to a regenerated one
(fixed per-receiver seed and sample grid; generation runs inside isolated_channel_rng, which restores every RNG), so a
larger capacity removes repeated Sionna calls without changing channel values, RNG streams or observation timing.
This module swaps in an OrderedDict whose ``popitem`` evicts only above the configured capacity: the same LRU policy.
Cost: about 3.1 MB GPU memory per entry at 15 cells x 40 UEs.
"""
from __future__ import annotations
import os
from collections import OrderedDict


class LargeLRU(OrderedDict):
    def __init__(self, capacity, items=()):
        super().__init__(items)
        self.capacity = int(capacity)

    def popitem(self, last=True):
        if len(self) > self.capacity:
            return super().popitem(last)
        return None


def capacity_from_env():
    value = int(os.environ.get('ORAN_RT_CIR_CACHE', '12'))
    if value < 12:
        raise ValueError('CIR cache capacity below the original 12 entries')
    return value


def install(world):
    """Enlarge world.radio's CIR cache if ORAN_RT_CIR_CACHE > 12 (keeps any existing entries and their order)."""
    cap = capacity_from_env()
    if cap > 12:
        radio = world.radio
        radio.cache = LargeLRU(cap, radio.cache.items())
    return world
