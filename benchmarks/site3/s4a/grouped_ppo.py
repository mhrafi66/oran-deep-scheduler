"""Stage 4a, workstream B: OPT-IN grouped (concurrent multi-stream) replay for the SAME X-C PPO update.

What is independent: within one PPO epoch the actor parameters are fixed (optimizer.step happens after all records), so
the teacher-forced replays of the 48 recorded site decisions are independent of each other. Within ONE record, the X
decision stays sequential (goal/bundle round j depends on rounds < j through used/targeted state; residual stage j on
stages < j). Replays use no RNG (actions are teacher-forced; generator=None; no dropout).

What this module does: the independent per-record replays (behaviour-likelihood check, the differentiable PPO forward of
each epoch, the post-epoch KL/drift check, and the surrogate-gradient diagnostic forward) are issued concurrently from a
pool of worker threads, each on its own CUDA stream, so the GPU executes several records' kernels together and one
record's host synchronisations overlap other records' work. Every order-sensitive step is kept in the ORIGINAL record
order on the main thread: advantage lookup, trust-guard early exit, loss formation, backward() (hence gradient
accumulation order), float accumulation of loss/KL/drift, gradient clipping, optimizer.step, accept/rollback.
The PPO objective, epochs, clip, guards and optimizer-step boundaries are copied verbatim from prefix_ppo_epochs /
surrogate_gradient (frozen X tree); only the scheduling of the independent forwards changes.
"""
from __future__ import annotations
import copy, math, threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import torch
from oran_scheduler.rl.portfolio.prefix_training import replay_components

STATS = dict(grouped_forwards=0, groups=0)
_POOL = {}


def _pool(workers):
    if workers not in _POOL:
        _POOL[workers] = (ThreadPoolExecutor(max_workers=workers), [torch.cuda.Stream() for _ in range(workers)], threading.local())
    return _POOL[workers]


def grouped_replay(actor, snaps, *, workers, grad):
    """replay_components(actor, s) for every snapshot, concurrently on `workers` CUDA streams; results in input order."""
    pool, streams, _ = _pool(workers)
    caller = torch.cuda.current_stream()
    ready = torch.cuda.Event(); ready.record(caller)
    def job(i):
        s = streams[i % workers]
        s.wait_event(ready)
        with torch.cuda.stream(s), (nullcontext() if grad else torch.no_grad()):
            torch.set_grad_enabled(grad)
            out = replay_components(actor, snaps[i])
        ev = torch.cuda.Event(); ev.record(s)
        return out, ev
    res = list(pool.map(job, range(len(snaps))))
    for _, ev in res:
        caller.wait_event(ev)
    STATS['grouped_forwards'] += len(snaps); STATS['groups'] += 1
    return [r for r, _ in res]


def make_prefix_ppo_epochs(workers, group_grad=True):
    def prefix_ppo_epochs(actor, reference, optimizer, batch, *, epochs=4, clip=.1, entropy_coefficient=.001, max_log_ratio=.2, max_grad_norm=1.):
        if epochs not in range(1, 5) or not 0 < clip < 1 or entropy_coefficient < 0:
            raise ValueError('Invalid prefix PPO configuration')
        if any(p.requires_grad for p in reference.parameters()):
            raise ValueError('Frozen generating actor required')
        device = next(actor.parameters()).device
        entries = [(r.tti_index, c, s) for r in batch.trajectory.records for c, s in sorted(r.actors.items())]
        if any(s.architecture == 'T' for _, _, s in entries):
            raise ValueError('grouped replay implemented for X/R prefix PPO only (no T selector branch)')
        snaps = [s for _, _, s in entries]
        max_behavior_error = 0.
        with torch.no_grad():
            olds = grouped_replay(reference, snaps, workers=workers, grad=False)
            for (old, _), snap in zip(olds, snaps):
                max_behavior_error = max(max_behavior_error, float((old.cpu().double() - snap.old_components.double()).abs().max()))
                if not torch.allclose(old.cpu().double(), snap.old_components.double(), atol=2e-4, rtol=2e-5):
                    raise ValueError('Reference does not reproduce generating likelihood')
        reports = []
        for epoch in range(epochs):
            before = copy.deepcopy(actor.state_dict()); opt_before = copy.deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            selector_pg = None
            outs = grouped_replay(actor, snaps, workers=workers, grad=True) if group_grad else None
            for k, (t, c, snap) in enumerate(entries):
                new, entropy = outs[k] if group_grad else replay_components(actor, snap)   # exact variant: original sequential forward/backward
                old = snap.old_components.to(new)
                mask = snap.genuine.to(device)
                delta = new - old
                if not torch.isfinite(delta).all() or (bool(mask.any()) and float(delta[mask].abs().max()) > max_log_ratio):
                    optimizer.zero_grad(set_to_none=True)
                    return reports + [dict(epoch=epoch, accepted=False, reason='pre-update trust guard')]
                a = new.new_tensor([batch.advantages.get((t, c, j), 0.) / batch.advantage_scale for j in range(len(new))])
                ratio = delta.exp()
                loss = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * mask).sum()
                loss = (loss - entropy_coefficient * (entropy * mask).sum()) / len(batch.frames)
                if not bool(torch.isfinite(entropy).all()) or not bool(torch.isfinite(loss)):
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError('Nonfinite prefix entropy/objective')
                if loss.requires_grad:
                    loss.backward()
                total += float(loss.detach())
            del outs
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            if not torch.isfinite(norm) or float(norm) <= 0:
                optimizer.zero_grad(set_to_none=True)
                raise ValueError('No finite actor gradient')
            optimizer.step()
            try:
                with torch.no_grad():
                    if any(not bool(torch.isfinite(p).all()) for p in actor.parameters()):
                        raise FloatingPointError('Nonfinite updated policy parameter')
                    drift = 0.; world_kl = 0.
                    for snap, (new, entropy) in zip(snaps, grouped_replay(actor, snaps, workers=workers, grad=False)):
                        if not bool(torch.isfinite(new).all()) or not bool(torch.isfinite(entropy).all()):
                            raise FloatingPointError('Nonfinite updated native policy')
                        mask = snap.genuine.to(device)
                        if bool(mask.any()):
                            log_ratio = (new - snap.old_components.to(new))[mask]
                            world_kl += float((log_ratio.exp() - 1 - log_ratio).sum()) / len(batch.frames)
                            drift = max(drift, float((new - snap.old_components.to(new))[mask].abs().max()))
            except Exception:
                actor.load_state_dict(before); optimizer.load_state_dict(opt_before)
                raise
            accepted = math.isfinite(drift) and drift <= max_log_ratio and math.isfinite(world_kl) and world_kl <= .02 * 21
            if not accepted:
                actor.load_state_dict(before); optimizer.load_state_dict(opt_before)
            changed = sum(not torch.equal(before[k], v) for k, v in actor.state_dict().items())
            reports.append(dict(epoch=epoch, accepted=accepted, loss=total, changed_parameter_tensors=changed, world_kl_estimate=world_kl,
                                gradient_norm=float(norm), max_log_ratio=drift, behavior_replay_absmax=max_behavior_error,
                                selector_policy_grad_norm=(float(selector_pg.norm()) if selector_pg is not None else 0.),
                                selector_head_changed=any(k.startswith('selector.score.') and not torch.equal(v, before[k]) for k, v in actor.state_dict().items()),
                                advantage_scale=batch.advantage_scale))
            if not accepted: break
        return reports
    return prefix_ppo_epochs


def make_surrogate_gradient(workers):
    def surrogate_gradient(actor, batch, *, entropy_coefficient):
        params = [p for p in actor.parameters() if p.requires_grad]
        device = params[0].device
        grads = [torch.zeros_like(p, dtype=torch.float64) for p in params]
        clip = .1
        entries = [(record.tti_index, c, snap) for record in batch.trajectory.records for c, snap in sorted(record.actors.items())]
        outs = grouped_replay(actor, [s for _, _, s in entries], workers=workers, grad=True)
        for (t, c, snap), (new, entropy) in zip(entries, outs):
            mask = snap.genuine.to(device)
            if not bool(mask.any()):
                continue
            old = snap.old_components.to(new)
            a = new.new_tensor([batch.advantages.get((t, c, j), 0.) / batch.advantage_scale for j in range(len(new))])
            ratio = (new - old).exp()
            loss = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * mask).sum()
            loss = (loss - entropy_coefficient * (entropy * mask).sum()) / len(batch.frames)
            if not loss.requires_grad:
                continue
            for acc, g in zip(grads, torch.autograd.grad(loss, params, allow_unused=True)):
                if g is not None:
                    acc += g.double()
        return torch.cat([g.flatten() for g in grads]).cpu()
    return surrogate_gradient
