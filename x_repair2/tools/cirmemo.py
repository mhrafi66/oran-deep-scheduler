"""Experiment-harness memo for the deterministic Sionna CIR of (receiver, TTI) under a fixed layout/channel seed.
The PHY source is unchanged; only TemporalRadio._cir's 12-entry LRU is bypassed with an unbounded per-radio-seed memo."""
from oran_scheduler.simulator import phase4_temporal_radio as R
_SRC = R.TemporalRadio._cir
_MEMO = {}
STATS = dict(hits=0, misses=0)
def _cir(self, u, t, *, dense=False):
    if dense:
        return _SRC(self, u, t, dense=True)
    key = (self.seed, self.p.users, self.p.active_cells, self.p.prbs, self.p.speed_kmh, str(self.device), u, t)
    if key in _MEMO:
        STATS['hits'] += 1
        return _MEMO[key]
    STATS['misses'] += 1
    pair = _SRC(self, u, t)
    self.cache.clear()
    _MEMO[key] = pair
    return pair
def install():
    R.TemporalRadio._cir = _cir
def clear():
    _MEMO.clear()
