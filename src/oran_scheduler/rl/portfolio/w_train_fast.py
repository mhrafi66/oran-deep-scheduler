"""Opt-in EXACT W training accelerations (reference: w_actor.py, w_physical_vmpo.py, w_adaptive_vmpo.py; unchanged).

The reference files are protected originals; nothing here edits them. ``install()`` rebinds, at run time and only when
requested through environment variables read by rwt/learner.py:

* ORAN_W_ACTOR_IMPL=exact_fast -> WWholeGroupActor.logits: verbatim except the per-group slack minimum. The reference
  runs a 1,013-iteration Python loop (``slack[catalogue[g]].min()`` with a blocking ``bool(catalogue[g].any())``); here
  one masked ``amin`` over the same members. A minimum involves no rounding, so the values are bitwise identical, and
  ``slack = obs.ue[:, 14]`` is observation data, so this branch carries no parameter gradient: forward AND parameter
  gradients are unchanged. Every other operation (encoder, member/pair maxima with their gradient tie-splitting,
  einsum sums, scoring MLP, cardinality prior) is the reference code.
* ORAN_W_VMPO_IMPL=cached -> _whole_world_replay_and_reference_kl: per (batch, frozen reference) cache of the device
  observations, legal masks and recorded actions, the recorded-action legality and live-support checks (functions of
  the observation and the constant catalogue only), and the frozen reference logits with the behaviour-logp
  verification. Live-policy logits, log-probabilities and the exact masked KL are recomputed on every call, in the
  reference order. Validity: the reference must be frozen (requires_grad False) and its parameters unmodified
  (tensor _version counters checked on every call); otherwise the cache is rebuilt.
"""
from __future__ import annotations
import math
import os
import torch
from torch.nn import functional as F

STATS = dict(replay_calls=0, cache_builds=0, cached_reference_reuses=0)


def logits_exact_fast(self, obs):
    """WWholeGroupActor.logits with the slack-minimum loop vectorised (bitwise; no parameter gradient path)."""
    obs.validate()
    ue, rb, ctx = self.encoder(obs)
    em = self.member(torch.cat((ue[None].expand(18, -1, -1), obs.edge.permute(1, 0, 2)), dim=-1))
    mem = self.catalogue.to(ue.dtype)
    counts = mem.sum(-1).clamp_min(1)
    sums = torch.einsum('gk,mkd->mgd', mem, em)
    member_max = []
    for m in range(18):
        mm = em[m][None, :, :].masked_fill(~self.catalogue[:, :, None], torch.finfo(ue.dtype).min)
        v = mm.amax(dim=1)
        member_max.append(torch.where(self.catalogue.any(1)[:, None], v, torch.zeros_like(v)))
    member_max = torch.stack(member_max)
    pairs = self.pair(obs.pair)
    offdiag = (~torch.eye(10, dtype=torch.bool, device=mem.device))
    pairmask = self.catalogue[:, :, None] & self.catalogue[:, None, :] & offdiag[None, :, :]
    valid_pair = obs.pair[..., 2] > .5
    pairs = pairs * valid_pair[..., None]
    pc = torch.einsum('gij,mij->mg', pairmask.to(ue.dtype), valid_pair.to(ue.dtype)).clamp_min(1)
    pair_mean = torch.einsum('gij,mijd->mgd', pairmask.to(ue.dtype), pairs) / pc[:, :, None]
    pair_max = []
    for m in range(18):
        x = pairs[m][None, :, :, :].masked_fill(~(pairmask & valid_pair[m][None])[:, :, :, None], torch.finfo(ue.dtype).min)
        x = x.amax((1, 2))
        pair_max.append(torch.where((pairmask & valid_pair[m][None]).any((1, 2))[:, None], x, torch.zeros_like(x)))
    pair_max = torch.stack(pair_max)
    sizes = self.catalogue.sum(-1).to(ue.dtype)
    rank = (mem @ obs.ranks.to(ue.dtype))
    raw_backlog = torch.expm1(obs.ue[:, 0].clamp(0, 1) * math.log1p(2 ** 20))
    backlog = torch.log1p(mem @ raw_backlog).clamp_max(math.log1p(2 ** 20)) / math.log1p(2 ** 20)
    slack = obs.ue[:, 14]
    # ---- the only change: exact vectorised group minimum (reference: 1,013-iteration loop) ----
    member = self.catalogue
    filled = slack[None, :].expand(member.shape[0], -1).masked_fill(~member, float('inf'))
    slack_min = torch.where(member.any(1), filled.amin(1), slack.new_zeros(()))
    # --------------------------------------------------------------------------------------------
    extras = torch.stack((sizes / 8, rank / 16, backlog, slack_min), dim=-1)
    extras = extras[None, :, :].expand(18, -1, -1)
    feat = torch.cat((sums, member_max, pair_mean, pair_max, extras), dim=-1)
    assert feat.shape == (18, 1013, 100)
    raw = self.final(F.silu(self.group(feat) + self.rbg(rb)[:, None, :] + self.context(ctx)[None, None, :])).squeeze(-1)
    return raw + self.cardinality_prior(obs)


_CACHE = {}


def _ref_versions(reference):
    return tuple(p._version for p in reference.parameters()) + tuple(b._version for b in reference.buffers())


def _build(actor, reference, batch, device):
    from .learning_core import exact_masked_categorical_kl  # noqa: F401  (same helper as the reference)
    entries = []
    for t in batch.decision_ttis:
        record = batch.trajectory.records[t]
        cells = []
        for cid, snap in sorted(record.actors.items()):
            if snap.architecture != 'W' or snap.observation.tti_index != record.tti_index:
                raise ValueError('Recorded W action/physical TTI mismatch')
            if batch.dual_version is not None and snap.dual_version != batch.dual_version:
                raise ValueError('W frozen dual versions differ')
            obs = snap.observation.to(device)
            trace = snap.native_trace
            legal = trace.legal_masks.to(device)
            actions = trace.actions.to(device).long()
            if legal.shape != (18, 1013) or actions.shape != (18,):
                raise ValueError('W must retain exactly 18 whole-group categorical distributions')
            if not bool(legal.gather(-1, actions[:, None]).all()):
                raise ValueError('Illegal recorded W action')
            if not torch.equal(actor.valid_groups(obs), legal):          # obs + constant catalogue only
                raise ValueError('W legal support changed since behavior sampling')
            with torch.no_grad():
                old_logits = reference.logits(obs)
                old_masked = old_logits.masked_fill(~legal, torch.finfo(old_logits.dtype).min)
                old_lp = F.log_softmax(old_masked, dim=-1).gather(-1, actions[:, None]).sum()
                if not torch.allclose(old_lp.cpu(), snap.old_logp, atol=2e-4, rtol=2e-5):
                    raise ValueError('Frozen W reference does not reproduce recorded behavior logp')
            cells.append((obs, legal, actions, old_logits))
        if not cells:
            raise ValueError('W physical decision TTI must contain a sampled action')
        entries.append(cells)
    STATS['cache_builds'] += 1
    return entries


def replay_and_reference_kl_cached(actor, reference, batch):
    """_whole_world_replay_and_reference_kl with cohort-scoped reuse of frozen-reference work (bitwise outputs)."""
    from .learning_core import exact_masked_categorical_kl
    device = next(actor.parameters()).device
    if next(reference.parameters()).device != device:
        raise ValueError('Behavior reference and live W actor must use one device')
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError('cached W replay requires a frozen reference')
    key = (id(batch), id(reference), str(device))
    hit = _CACHE.get(key)
    if hit is None or hit[0] is not batch or hit[1] is not reference or hit[2] != _ref_versions(reference):
        _CACHE.clear()                                           # one live cohort at a time
        hit = (batch, reference, _ref_versions(reference), _build(actor, reference, batch, device))
        _CACHE[key] = hit
    else:
        STATS['cached_reference_reuses'] += 1
    STATS['replay_calls'] += 1
    new_world_lps, kl_world = [], []
    for cells in hit[3]:
        cell_lps, cell_kls = [], []
        for obs, legal, actions, old_logits in cells:
            new_logits = actor.logits(obs)
            new_masked = new_logits.masked_fill(~legal, torch.finfo(new_logits.dtype).min)
            lp = F.log_softmax(new_masked, dim=-1).gather(-1, actions[:, None]).sum()
            exact_kl = exact_masked_categorical_kl(old_logits, new_logits, legal).sum()
            cell_lps.append(lp); cell_kls.append(exact_kl)
        new_world_lps.append(torch.stack(cell_lps).sum())
        kl_world.append(torch.stack(cell_kls).sum())
    return torch.stack(new_world_lps), torch.stack(kl_world)


_ORIG = {}


def install(actor_impl=None, vmpo_impl=None):
    """Opt-in rebinding; defaults read ORAN_W_ACTOR_IMPL / ORAN_W_VMPO_IMPL ('reference' = original functions)."""
    from . import w_actor as WA, w_adaptive_vmpo as WAV, w_physical_vmpo as WPV
    if not _ORIG:
        _ORIG.update(logits=WA.WWholeGroupActor.logits, adaptive=WAV._whole_world_replay_and_reference_kl,
                     physical=WPV._whole_world_replay_and_reference_kl)
    actor_impl = actor_impl or os.environ.get('ORAN_W_ACTOR_IMPL', 'reference')
    vmpo_impl = vmpo_impl or os.environ.get('ORAN_W_VMPO_IMPL', 'reference')
    if actor_impl not in ('reference', 'exact_fast') or vmpo_impl not in ('reference', 'cached'):
        raise ValueError(f'Unknown W implementation {actor_impl!r}/{vmpo_impl!r}')
    WA.WWholeGroupActor.logits = logits_exact_fast if actor_impl == 'exact_fast' else _ORIG['logits']
    WAV._whole_world_replay_and_reference_kl = replay_and_reference_kl_cached if vmpo_impl == 'cached' else _ORIG['adaptive']
    WPV._whole_world_replay_and_reference_kl = replay_and_reference_kl_cached if vmpo_impl == 'cached' else _ORIG['physical']
    _CACHE.clear()
    return actor_impl, vmpo_impl
