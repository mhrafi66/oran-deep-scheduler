"""Opt-in fast R/T prefix critic workloads (reference: prefix_training.freeze_prefix_batch / fit_prefix_values).

Modes (ORAN_RT_CRITIC_IMPL, read by rwt/learner.py; default 'reference' = original functions):

* 'exact'  - BITWISE. freeze_prefix_batch: every frame is staged on the device and validated once (the reference
             re-copies all 21 cells' tensors and re-validates on EVERY critic call), and the frame-only per-cell
             encoder output plus each distinct prefix-conditioned per-cell result are computed once per frame and
             reused (no autograd in this pass: identical kernels on identical inputs). fit_prefix_values: frames
             staged/validated once; otherwise the reference's per-row forward/backward/accumulation order.
* 'shared' - NEAR-EXACT, separately opt-in. As 'exact' for freeze; fit_prefix_values builds one autograd graph per
             frame (encoder once, each distinct per-cell prefix-conditioned block once, one cross-cell tail + value
             head per row) and calls backward once per frame. Forward predictions, per-row losses and the reported
             loss total are bitwise the reference's; parameter gradients are the same sum in a different
             floating-point summation order (so updated weights differ in the last bits).

Caches never outlive one call/epoch: parameters are constant within an epoch (one optimizer step per epoch), and
every cache is rebuilt after each step. Unsupported critic types fall back to the reference functions.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from . import prefix_training as _ref
from .prefix_training import FrozenPrefixBatch, initial_prefix, ordered_prefixes
from .physical_returns import completed_cohort_targets, physical_boundary_gae
from .network_models import FullPoolNetworkValue

STATS = dict(rows=0, cell_evaluations=0, cell_reuses=0, encoder_calls=0, frames_staged=0)


def _scaled_types():
    """Critic classes whose forward is FullPoolNetworkValue.forward(...) / 1024 (R/T PhysicalUnitValue, X XPhysicalPrefixValue)."""
    out = {}
    try:
        from .rwt.learner import PhysicalUnitValue
        out[PhysicalUnitValue] = 1024.
    except Exception:
        pass
    try:
        from .x_integrated_value import XPhysicalPrefixValue
        out[XPhysicalPrefixValue] = None          # divides by its own class attribute `scale`
    except Exception:
        pass
    return out


def _supported(critic):
    rep = getattr(critic, 'representation', None)
    return ((type(critic) is FullPoolNetworkValue or type(critic) in _scaled_types()) and rep is not None and rep.conditioned)


def _scale(critic):
    return type(critic) in _scaled_types()


class _Frame:
    """One staged + validated frame with its per-cell encoder outputs (computed lazily, per call/epoch)."""

    def __init__(self, frame, device):
        self.frame = frame.to(device)            # same _tree_copy as the reference's per-call frame.to(device)
        self.frame.validate()                    # the reference validates on every forward; frames are immutable
        self.mask = None
        self.enc = None
        self.cache = {}
        STATS['frames_staged'] += 1

    def encode(self, rep):
        if self.enc is None:
            enc = []
            for full in self.frame.cells:
                u, b, g = rep.encoder(full)
                valid = torch.cat((full.ue_valid, torch.ones(19, dtype=torch.bool, device=u.device)))
                rank = torch.where(full.ue[:, 12] >= .5, 1., (full.ue[:, 10] * 2).round().clamp(1, 2))
                enc.append((full, u, b, g, valid, rank))
                STATS['encoder_calls'] += 1
            self.enc = enc
        return self.enc

    def ue_mask(self):
        if self.mask is None:
            self.mask = torch.stack([x.ue_valid for x in self.frame.cells])
        return self.mask


def _cell_key(p_cpu, cid):
    return (cid, p_cpu.incidence[cid].numpy().tobytes(), p_cpu.stopped[cid].numpy().tobytes(),
            p_cpu.selected[cid].numpy().tobytes(), p_cpu.targeted[cid].numpy().tobytes(),
            p_cpu.goal_depth[cid].numpy().tobytes(), p_cpu.position[cid].numpy().tobytes())


def _local(rep, enc_c, prefix, cid):
    """NetworkRepresentation.forward's per-cell body, verbatim, for one cell."""
    full, u, b, g, valid, rank = enc_c
    x = torch.cat((u, b, g[None]), 0)
    inc = prefix.incidence[cid].to(u.dtype)
    up = torch.stack((inc.sum(0) / 18, prefix.selected[cid], prefix.targeted[cid],
                      prefix.goal_depth[cid], full.eligible), -1).to(u.dtype)
    bp = torch.stack((inc.sum(1) / 8, (inc * rank[None]).sum(1) / 16,
                      prefix.stopped[cid]), -1).to(u.dtype)
    x = x + torch.cat((rep.ue_prefix(up), rep.band_prefix(bp),
                       rep.position(prefix.position[cid])[None]), 0)
    example = SimpleNamespace(full=full, incidence=prefix.incidence[cid])
    for block in rep.action_blocks:
        x = block(x, valid, example)
    scores = rep.pool_score(x).squeeze(-1).masked_fill(~valid, -torch.inf)
    return (scores.softmax(0)[:, None] * x).sum(0), x[:40]


def _predict(critic, fr, prefix, device):
    """critic(frame, prefix) with per-frame reuse of the encoder and of identical per-cell prefix inputs."""
    rep = critic.representation
    enc = fr.encode(rep)
    p_cpu = prefix if prefix.incidence.device.type == 'cpu' else prefix.to('cpu')
    p_dev = None
    cells, users = [], []
    for cid in range(21):
        key = _cell_key(p_cpu, cid)
        hit = fr.cache.get(key)
        if hit is None:
            if p_dev is None:
                p_dev = prefix.to(device)
            hit = _local(rep, enc[cid], p_dev, cid)
            fr.cache[key] = hit
            STATS['cell_evaluations'] += 1
        else:
            STATS['cell_reuses'] += 1
        cells.append(hit[0]); users.append(hit[1])
    local = torch.stack(cells)
    network = torch.cat((local, (local.mean(0) + rep.global_seed)[None]), 0)
    for block in rep.cell_blocks:
        network = block(network, fr.frame.links)
    u, c = torch.stack(users), local + network[:21]
    costs = critic.ue_cost(torch.cat((u, c[:, None].expand(-1, 40, -1)), -1)).squeeze(-1) * fr.ue_mask()
    out = torch.cat((critic.reward(c), costs, critic.classes(c)), -1)
    STATS['rows'] += 1
    if not _scale(critic):
        return out
    st = _scaled_types()[type(critic)]
    return out / (critic.scale if st is None else st)


@torch.no_grad()
def freeze_prefix_batch(trajectory, frames, critic, duals, *, trace_lambda=.95):
    """Bitwise equivalent of prefix_training.freeze_prefix_batch."""
    if not _supported(critic):
        return _ref.freeze_prefix_batch(trajectory, frames, critic, duals, trace_lambda=trace_lambda)
    if trajectory.architecture not in ('R', 'X', 'T') or len(frames) != len(trajectory.records):
        raise ValueError('Native complete R/X/T cohort and all public frames required')
    device = next(critic.parameters()).device
    staged = [_Frame(f, device) for f in frames]
    starts = torch.stack([_predict(critic, fr, initial_prefix(r), device).cpu().double()
                          for fr, r in zip(staged, trajectory.records)])
    raw = completed_cohort_targets(trajectory, duals)
    gae = physical_boundary_gae(raw, torch.cat((starts, torch.zeros(1, 21, 44, dtype=torch.float64))),
                                trace_lambda=trace_lambda)
    examples = tuple(e for r in trajectory.records for e in ordered_prefixes(r))
    advantages = {}
    targets_dev = {}
    for e in examples:
        value = _predict(critic, staged[e.tti], e.prefix, device).cpu().double()
        delta = gae.component_value_targets[e.tti] - value
        scalar = (delta[:, 0] - (delta[:, 1:] * raw.duals).sum(-1)).mean()
        advantages[(e.tti, e.cell, e.component)] = float(scalar)
    vals = torch.tensor(list(advantages.values()), dtype=torch.float64)
    if vals.numel() < 2 or not torch.isfinite(vals).all():
        raise ValueError('Insufficient finite native-prefix training samples')
    scale = float(vals.std(unbiased=False))
    if scale < 1e-12:
        raise ValueError('No physical-return contrast; do not claim actor learning')
    return FrozenPrefixBatch(trajectory, tuple(frames), examples, gae.component_value_targets, advantages, scale, starts)


def _fit_exact(critic, optimizer, batch, epochs, loss_scale):
    """prefix_training.fit_prefix_values with frames staged/validated once (bitwise: same per-row graph and order)."""
    device = next(critic.parameters()).device
    rows = [(t, initial_prefix(r)) for t, r in enumerate(batch.trajectory.records)]
    rows += [(e.tti, e.prefix) for e in batch.examples]
    staged = {}
    for t, _ in rows:
        if t not in staged:
            f = batch.frames[t].to(device); f.validate(); staged[t] = f
    # skip the per-call validate: frames are immutable and validated above
    reports = []
    for _ in range(epochs):
        before = copy.deepcopy(critic.state_dict())
        optimizer.zero_grad(set_to_none=True); total = 0.
        for t, prefix in rows:
            frame = staged[t]
            prediction = _forward_novalidate(critic, frame, prefix.to(device))
            target = batch.targets[t].to(prediction)
            loss = critic.loss(prediction * loss_scale, target * loss_scale, frame) / len(rows)
            if not torch.isfinite(loss): raise ValueError('Nonfinite value loss')
            loss.backward(); total += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite value gradient')
        optimizer.step()
        changed = sum(not torch.equal(before[k], v) for k, v in critic.state_dict().items())
        reports.append(dict(loss=total, gradient_norm=float(norm), changed_parameter_tensors=changed))
    return reports


class _NoValidate:
    """Frame proxy whose validate() is a no-op (already validated once); attribute access passes through."""
    __slots__ = ('_f',)

    def __init__(self, f):
        object.__setattr__(self, '_f', f)

    def validate(self):
        return None

    def __getattr__(self, k):
        return getattr(self._f, k)


def _forward_novalidate(critic, frame, prefix):
    return critic(_NoValidate(frame), prefix)


def _fit_shared(critic, optimizer, batch, epochs, loss_scale):
    """Near-exact: one graph + one backward per frame; forward values and losses bitwise, gradient sum order differs."""
    device = next(critic.parameters()).device
    rows = [(t, initial_prefix(r)) for t, r in enumerate(batch.trajectory.records)]
    rows += [(e.tti, e.prefix) for e in batch.examples]
    groups = {}
    for i, (t, p) in enumerate(rows):
        groups.setdefault(t, []).append((i, p))
    staged = {t: _Frame(batch.frames[t], device) for t in groups}
    reports = []
    for _ in range(epochs):
        before = copy.deepcopy(critic.state_dict())
        optimizer.zero_grad(set_to_none=True)
        losses = [None] * len(rows)
        for t in sorted(groups):
            fr = staged[t]
            fr.enc, fr.cache = None, {}                   # learned caches die at every optimizer step
            acc = None
            for i, prefix in groups[t]:
                prediction = _predict(critic, fr, prefix, device)
                target = batch.targets[t].to(prediction)
                loss = critic.loss(prediction * loss_scale, target * loss_scale, fr.frame) / len(rows)
                losses[i] = loss.detach()
                acc = loss if acc is None else acc + loss
            acc.backward()
            fr.enc, fr.cache = None, {}
        vals = torch.stack(losses)
        if not bool(torch.isfinite(vals).all()):
            optimizer.zero_grad(set_to_none=True)
            raise ValueError('Nonfinite value loss')
        total = 0.
        for v in vals.tolist():                          # reference: total += float(loss) in row order
            total += v
        norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite value gradient')
        optimizer.step()
        changed = sum(not torch.equal(before[k], v) for k, v in critic.state_dict().items())
        reports.append(dict(loss=total, gradient_norm=float(norm), changed_parameter_tensors=changed))
    return reports


def make_fit(mode):
    def fit_prefix_values(critic, optimizer, batch, *, epochs=1, loss_scale=1024.):
        if not _supported(critic):
            return _ref.fit_prefix_values(critic, optimizer, batch, epochs=epochs, loss_scale=loss_scale)
        if mode == 'exact':
            return _fit_exact(critic, optimizer, batch, epochs, loss_scale)
        return _fit_shared(critic, optimizer, batch, epochs, loss_scale)
    fit_prefix_values.mode = mode
    return fit_prefix_values


def select(name=None):
    """-> (freeze_prefix_batch, fit_prefix_values) for ORAN_RT_CRITIC_IMPL in {reference, exact, shared}."""
    name = name or 'reference'
    if name == 'reference':
        return _ref.freeze_prefix_batch, _ref.fit_prefix_values
    if name in ('exact', 'shared'):
        return freeze_prefix_batch, make_fit(name)
    if name == 'graph':
        from .critic_graph import fit_prefix_values as _graph_fit
        return freeze_prefix_batch, _graph_fit
    raise ValueError(f'Unknown critic implementation {name!r}')
