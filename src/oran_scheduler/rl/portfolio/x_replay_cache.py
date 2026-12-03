"""Opt-in EXACT replay-input staging (ORAN_X_REPLAY_CACHE=1): reuse each recorded snapshot's device copies.

Reference (physical_trajectory, unchanged): every ``snapshot.replay(actor)`` deep-copies the recorded native trace, full
public state, observation and X auxiliaries to the actor's device (``_tree_copy``). PPO replays each snapshot about six
times per update (behaviour check, gradient and KL passes per epoch, diagnostic gradient). The recorded inputs are
immutable, so the copies are made once per (snapshot, device) and reused; the replay itself (live actor forward, legal
masks, log-probabilities) is the reference call. Validity: the replay must not mutate its inputs -- verified bitwise
against the reference on the measured X workloads.
"""
from __future__ import annotations

_ORIG = {}


def install(enabled=True):
    from . import physical_trajectory as PTJ
    from .replay import replay_native_trace
    cls = PTJ.PortfolioRecordedDecision
    if 'replay' not in _ORIG:
        _ORIG['replay'] = cls.replay
    if not enabled:
        cls.replay = _ORIG['replay']
        return False

    def replay(self, actor):
        device = next(actor.parameters()).device
        cache = getattr(self, '_x_replay_dev_cache', None)
        if cache is None or cache[0] != device:
            cache = (device, PTJ._tree_copy(self.native_trace, device), PTJ._tree_copy(self.full_public, device),
                     PTJ._tree_copy(self.observation, device), PTJ._tree_copy(self.x_aux, device))
            object.__setattr__(self, '_x_replay_dev_cache', cache)
        _, old, full, obs, aux = cache
        return replay_native_trace(self.architecture, actor, full if self.architecture == 'T' else obs, old, x_aux=aux,
                                   required_retries=self.forced_retry_ues if self.architecture == 'T' else ())
    cls.replay = replay
    return True
