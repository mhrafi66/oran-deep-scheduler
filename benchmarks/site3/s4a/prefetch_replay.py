"""Stage 4a, workstream B (exact, general): grouped prefetch of the NO-GRAD replays of one X-C update.

wrap(replay_components) returns a drop-in replacement. Under torch.no_grad, the first request for a registered snapshot
under a given (actor object, parameter versions) key replays ALL registered snapshots of the update concurrently
(grouped_ppo.grouped_replay: worker threads, one CUDA stream each; per-record outputs proven bitwise identical to the
sequential replay) and serves every later request from that cache. Any optimizer.step / rollback bumps the parameters'
version counters and invalidates the cache. Gradient-mode calls (PPO forward + backward, surrogate diagnostic) pass
through unchanged and stay sequential, so gradient accumulation order is untouched. Works for prefix_ppo_epochs
(16-slot window) and pooled_prefix_ppo_epochs (block_loo) without copying either function.
"""
from __future__ import annotations
import torch
import grouped_ppo as GP

STATS = dict(prefetches=0, served=0, passthrough_grad=0, passthrough_unregistered=0)


def wrap(original, workers):
    state = dict(order=[], index={}, key=None, cache=None)

    def register(snaps):
        state['order'] = list(snaps); state['index'] = {id(s): i for i, s in enumerate(snaps)}; state['key'] = None; state['cache'] = None

    def replay(actor, snap):
        if torch.is_grad_enabled():
            STATS['passthrough_grad'] += 1
            return original(actor, snap)
        i = state['index'].get(id(snap))
        if i is None:
            STATS['passthrough_unregistered'] += 1
            return original(actor, snap)
        key = (id(actor), tuple(p._version for p in actor.parameters()), tuple(p.data_ptr() for p in actor.parameters()))
        if key != state['key']:
            GP.replay_components = original
            state['cache'] = GP.grouped_replay(actor, state['order'], workers=workers, grad=False)
            state['key'] = key; STATS['prefetches'] += 1
        STATS['served'] += 1
        return state['cache'][i]

    replay.register = register
    return replay
