"""Opt-in CUDA-graph prefix-critic fit (ORAN_RT_CRITIC_IMPL=graph): one graphed forward+backward per row.

Reference: prefix_training.fit_prefix_values (per row: critic(frame, prefix) -> critic.loss(...)/len(rows) -> backward;
one Adam step per epoch). Here every row replays the captured kernels of that row's eager forward/backward:
* frames are staged and validated ONCE per fit call with the reference functions (parameter-independent);
* the blocks' constant token-type tensors are memoised for the lifetime of the graphs (bank-owned);
* graph sample inputs are private clones (make_graphed_callables keeps samples as static placeholders);
* parameter .grad buffers are pre-allocated zeros each epoch so every row accumulates IN PLACE in the reference row
  order (autograd would otherwise adopt the first row's static gradient view as .grad);
* per-row losses are graph outputs, cloned after each replay, and summed on the host in row order.
Bitwise equality to the reference is the TARGET and is verified (tests + measured workload), not assumed. Non-finite
losses raise the reference message after the epoch's rows and before clipping/Adam (the weights are never updated).
Unsupported critics/devices fall back to the reference function.
"""
from __future__ import annotations
import copy
from dataclasses import fields, is_dataclass, replace
import torch
from . import prefix_training as _ref
from .prefix_training import initial_prefix

STATS = dict(rows=0, captures=0, fallbacks=0)


def _leaves(x, out):
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif is_dataclass(x) and not isinstance(x, type):
        for f in fields(x):
            _leaves(getattr(x, f.name), out)
    elif isinstance(x, (tuple, list)):
        for v in x:
            _leaves(v, out)
    return out


def _rebuild(template, it):
    if isinstance(template, torch.Tensor):
        return next(it)
    if is_dataclass(template) and not isinstance(template, type):
        return replace(template, **{f.name: _rebuild(getattr(template, f.name), it) for f in fields(template)})
    if isinstance(template, tuple):
        return tuple(_rebuild(v, it) for v in template)
    if isinstance(template, list):
        return [_rebuild(v, it) for v in template]
    return template


class _Memo:
    def __init__(self):
        self.cache = {}; self.orig = torch.tensor

    def __enter__(self):
        orig, cache = self.orig, self.cache

        def tensor(data, *a, **k):
            dev = k.get('device')
            if isinstance(data, list) and dev is not None and not a and set(k) <= {'device'} and all(type(v) is int for v in data):
                key = (tuple(data), str(torch.device(dev)))
                if key not in cache:
                    cache[key] = orig(data, device=dev)
                return cache[key]
            return orig(data, *a, **k)
        torch.tensor = tensor
        return self

    def __exit__(self, *e):
        torch.tensor = self.orig


class _NoValidate:
    __slots__ = ('_f',)

    def __init__(self, f):
        object.__setattr__(self, '_f', f)

    def validate(self, *a, **k):
        return None

    def __getattr__(self, k):
        return getattr(self._f, k)


class _Row(torch.nn.Module):
    def __init__(self, critic, frame_t, prefix_t, loss_scale, n_rows):
        super().__init__()
        self.critic = critic; self.frame_t = frame_t; self.prefix_t = prefix_t; self.loss_scale = loss_scale
        self.n_rows = int(n_rows)     # Python int, exactly as the reference's /len(rows) (tensor-by-scalar kernel)
        self.nf = len(_leaves(frame_t, [])); self.np = len(_leaves(prefix_t, []))

    def forward(self, *flat):
        frame = _rebuild(self.frame_t, iter(flat[:self.nf]))
        prefix = _rebuild(self.prefix_t, iter(flat[self.nf:self.nf + self.np]))
        target = flat[self.nf + self.np]
        prediction = self.critic(_NoValidate(frame), prefix)
        target = target.to(prediction)
        loss = self.critic.loss(prediction * self.loss_scale, target * self.loss_scale, frame) / self.n_rows
        return loss, loss.detach()


class _Bank:
    def __init__(self, critic, loss_scale, n_rows):
        self.critic, self.loss_scale, self.n_rows = critic, loss_scale, n_rows
        self.memo = _Memo(); self.graph = None; self.sig = None

    def callable(self, frame, prefix, sample):
        sig = (tuple((tuple(x.shape), x.dtype) for x in _leaves(frame, [])), tuple((tuple(x.shape), x.dtype) for x in _leaves(prefix, [])))
        if self.graph is None:
            self.sig = sig
            mod = _Row(self.critic, frame, prefix, self.loss_scale, self.n_rows)
            sample = [x.detach().clone() for x in sample]
            with self.memo:
                with torch.no_grad():
                    mod(*sample)
                self.graph = torch.cuda.make_graphed_callables(mod, tuple(sample), num_warmup_iters=3)
            STATS['captures'] += 1
        elif sig != self.sig:
            raise _Fallback('row tensor structure differs from the captured template')
        return self.graph


class _Fallback(Exception):
    pass


_BANKS = {}


def _fit_graph(critic, optimizer, batch, epochs, loss_scale):
    device = next(critic.parameters()).device
    rows = [(t, initial_prefix(r)) for t, r in enumerate(batch.trajectory.records)]
    rows += [(e.tti, e.prefix) for e in batch.examples]
    staged = {}
    for t, _ in rows:
        if t not in staged:
            f = batch.frames[t].to(device); f.validate(); staged[t] = (f, _leaves(f, []))
    key = (id(critic), float(loss_scale), len(rows))     # the row count is a captured constant: recapture when it changes
    bank = _BANKS.get(key)
    if bank is None or bank.critic is not critic:
        _BANKS.clear(); bank = _Bank(critic, loss_scale, len(rows)); _BANKS[key] = bank
    reports = []
    for _ in range(epochs):
        before = copy.deepcopy(critic.state_dict())
        optimizer.zero_grad(set_to_none=True)
        for prm in critic.parameters():
            prm.grad = torch.zeros_like(prm)
        losses = []
        for t, prefix in rows:
            frame, fl = staged[t]
            p_dev = prefix.to(device)
            flat = list(fl) + _leaves(p_dev, []) + [batch.targets[t].to(device)]
            loss, value = bank.callable(frame, p_dev, flat)(*flat)
            loss.backward(); losses.append(value.clone()); STATS['rows'] += 1
        vals = torch.stack(losses)
        if not bool(torch.isfinite(vals).all()):
            optimizer.zero_grad(set_to_none=True)
            raise ValueError('Nonfinite value loss')
        total = 0.
        for v in vals.tolist():
            total += v
        norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite value gradient')
        optimizer.step()
        changed = sum(not torch.equal(before[k], v) for k, v in critic.state_dict().items())
        reports.append(dict(loss=total, gradient_norm=float(norm), changed_parameter_tensors=changed))
    return reports


def fit_prefix_values(critic, optimizer, batch, *, epochs=1, loss_scale=1024.):
    from . import critic_fast as CF
    if not CF._supported(critic) or next(critic.parameters()).device.type != 'cuda':
        return _ref.fit_prefix_values(critic, optimizer, batch, epochs=epochs, loss_scale=loss_scale)
    try:
        return _fit_graph(critic, optimizer, batch, epochs, loss_scale)
    except _Fallback:
        STATS['fallbacks'] += 1
        optimizer.zero_grad(set_to_none=True)
        return _ref.fit_prefix_values(critic, optimizer, batch, epochs=epochs, loss_scale=loss_scale)
