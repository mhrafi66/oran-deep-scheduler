"""Stage 7: OPT-IN genuinely site-local learner path (one base station = cells 0..2). Frozen trees are not modified.

What changes relative to the native (padded, 21-cell) prefix learners (R/T/X-A), and why:
* Critic input: a LocalFrame with ONLY the site's 3 cell tensors and the 3x3 block of published intra-site links.
  No other cell's public state, link row or column enters.
* Critic computation: the SAME critic modules and weights (shared per-cell E64 encoder, action blocks, pooling,
  cell relational blocks, heads) are applied to N = 3 cells. 3 encoder passes per row instead of 21; the global token
  is the mean over the 3 local cell tokens (native: mean over 21); cell attention runs over 3 + 1 tokens (native: 21 + 1).
  This changes the critic's context (it no longer attends to 18 silent/remote positions): a numerical/model change,
  reported as such. Weight and Adam-state tensors are reused unchanged (all shapes are cell-count independent).
* Targets: component GAE per cell on the site's OWN feedback rows [T,3,44] (physical_component_gae is per-element).
* Advantage: native scalar = mean over ALL 21 cells of (delta_reward - duals . delta_costs) at that prefix; local
  scalar = mean over the 3 site cells, with the site's own 3 dual rows. Its denominator is 3 (native 21).
* Critic loss: native masked mean over 21 cells x (1 reward + 40 UE costs (valid UEs) + 3 class costs); local masked mean
  over the 3 cells: same per-element normalization, local elements only.
Unchanged: actor, action space, recorded actions, PPO objective/clip/entropy/trust guards, epoch counts, row sets
(16 physical starts + genuine prefixes), loss scale 1024, gradient clipping, optimizer steps.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from types import SimpleNamespace
import copy, torch
from torch.nn import functional as F

SITE = (0, 1, 2)
COUNTERS = dict(encoder_calls=0, critic_rows=0, cells_per_row=set())


@dataclass(frozen=True)
class LocalLinks:
    features: torch.Tensor
    valid: torch.Tensor
    report_tti: int
    source_id: str


@dataclass(frozen=True)
class LocalFrame:
    cells: tuple
    links: LocalLinks

    def to(self, device):
        from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
        return _tree_copy(self, device)


def local_frame(frame, site=SITE):
    idx = list(site)
    L = frame.links
    return LocalFrame(tuple(frame.cells[c] for c in idx),
                      LocalLinks(L.features[idx][:, idx].clone(), L.valid[idx][:, idx].clone(), L.report_tti, L.source_id))


def local_prefix(prefix, site=SITE):
    idx = list(site)
    return replace(prefix, incidence=prefix.incidence[idx], stopped=prefix.stopped[idx], selected=prefix.selected[idx],
                   targeted=prefix.targeted[idx], goal_depth=prefix.goal_depth[idx], position=prefix.position[idx])


def _cell_block(block, x, links, n):
    """_CellRelationalBlock.forward with NUM_CELLS -> n (same parameters, same operations)."""
    from oran_scheduler.rl.phase6_r_network_critic import NUM_HEADS, HEAD_WIDTH, WIDTH
    h = block.ln1(x)
    q, k, v = block.qkv(h).reshape(n + 1, 3, NUM_HEADS, HEAD_WIDTH).unbind(1)
    logits = torch.einsum('ihd,jhd->hij', q, k) * (HEAD_WIDTH ** -.5)
    types = torch.tensor([0] * n + [1], device=x.device)
    logits = logits + block.typed_bias[types[:, None], types[None, :]].permute(2, 0, 1)
    known = links.valid.to(links.features.dtype)
    link_input = torch.cat((links.features, known[:, :, None]), dim=-1)
    logits[:, :n, :n] += block.link_bias(link_input).permute(2, 0, 1)
    weights = torch.softmax(logits, dim=-1)
    z = torch.einsum('hij,jhd->ihd', weights, v).reshape(n + 1, WIDTH)
    x = x + block.proj(z)
    return x + block.ff2(F.silu(block.ff1(block.ln2(x))))


def representation(rep, frame, prefix):
    """NetworkRepresentation.forward over len(frame.cells) cells (no 21-cell validate)."""
    if rep.conditioned and prefix is None:
        raise ValueError('An explicit predecision prefix is required')
    n = len(frame.cells)
    COUNTERS['critic_rows'] += 1; COUNTERS['cells_per_row'].add(n)
    users, cells = [], []
    for cid, full in enumerate(frame.cells):
        COUNTERS['encoder_calls'] += 1
        u, b, g = rep.encoder(full)
        valid = torch.cat((full.ue_valid, torch.ones(19, dtype=torch.bool, device=u.device)))
        x = torch.cat((u, b, g[None]), 0)
        if rep.conditioned:
            inc = prefix.incidence[cid].to(u.dtype)
            rank = torch.where(full.ue[:, 12] >= .5, 1., (full.ue[:, 10] * 2).round().clamp(1, 2))
            up = torch.stack((inc.sum(0) / 18, prefix.selected[cid], prefix.targeted[cid], prefix.goal_depth[cid], full.eligible), -1).to(u.dtype)
            bp = torch.stack((inc.sum(1) / 8, (inc * rank[None]).sum(1) / 16, prefix.stopped[cid]), -1).to(u.dtype)
            x = x + torch.cat((rep.ue_prefix(up), rep.band_prefix(bp), rep.position(prefix.position[cid])[None]), 0)
            example = SimpleNamespace(full=full, incidence=prefix.incidence[cid])
            for block in rep.action_blocks:
                x = block(x, valid, example)
        scores = rep.pool_score(x).squeeze(-1).masked_fill(~valid, -torch.inf)
        cells.append((scores.softmax(0)[:, None] * x).sum(0))
        users.append(x[:40])
    local = torch.stack(cells)
    network = torch.cat((local, (local.mean(0) + rep.global_seed)[None]), 0)
    for block in rep.cell_blocks:
        network = _cell_block(block, network, frame.links, n)
    return torch.stack(users), local + network[:n], network[-1]


def value(critic, frame, prefix, *, unit=1024.):
    """FullPoolNetworkValue.forward (+ PhysicalUnitValue /1024) for N local cells: [N,44]."""
    u, c, _ = representation(critic.representation, frame, prefix)
    mask = torch.stack([x.ue_valid for x in frame.cells])
    costs = critic.ue_cost(torch.cat((u, c[:, None].expand(-1, 40, -1)), -1)).squeeze(-1) * mask
    out = torch.cat((critic.reward(c), costs, critic.classes(c)), -1)
    return out / unit if unit else out


def loss(prediction, target, frame):
    n = len(frame.cells)
    mask = torch.cat((torch.ones(n, 1, dtype=torch.bool, device=prediction.device), torch.stack([c.ue_valid for c in frame.cells]),
                      torch.ones(n, 3, dtype=torch.bool, device=prediction.device)), -1)
    return ((prediction - target.detach()).square() * mask).sum() / mask.sum()


def freeze_local(trajectory, frames3, critic, duals3, *, trace_lambda=.95, unit=1024.):
    """freeze_prefix_batch restricted to the site: [T,3,44] values/targets, mean over 3 cells, 3 dual rows."""
    from oran_scheduler.rl.portfolio.prefix_training import initial_prefix, ordered_prefixes, FrozenPrefixBatch
    from oran_scheduler.rl.portfolio.numerical_targets import physical_component_gae
    device = next(critic.parameters()).device
    if any(set(r.actors) - set(SITE) for r in trajectory.records):
        raise ValueError('site-local learner received a remote cell decision')
    with torch.no_grad():
        starts = torch.stack([value(critic, f.to(device), local_prefix(initial_prefix(r)).to(device), unit=unit).cpu().double()
                              for f, r in zip(frames3, trajectory.records)])
        feedback = torch.stack([r.feedback[list(SITE)].double() for r in trajectory.records])            # site's own rows only
        values = torch.cat((starts, torch.zeros(1, len(SITE), 44, dtype=torch.float64)))
        _, tg = physical_component_gae(feedback.numpy(), values.numpy(), trace_lambda=trace_lambda, terminal=True)
        targets = torch.from_numpy(tg)
        lam = duals3.detach().cpu().double()
        examples = tuple(e for r in trajectory.records for e in ordered_prefixes(r))
        adv = {}
        for e in examples:
            v = value(critic, frames3[e.tti].to(device), local_prefix(e.prefix).to(device), unit=unit).cpu().double()
            delta = targets[e.tti] - v
            adv[(e.tti, e.cell, e.component)] = float((delta[:, 0] - (delta[:, 1:] * lam).sum(-1)).mean())   # mean over 3 cells
    vals = torch.tensor(list(adv.values()), dtype=torch.float64)
    if vals.numel() < 2 or not torch.isfinite(vals).all():
        raise ValueError('Insufficient finite native-prefix training samples')
    scale = float(vals.std(unbiased=False))
    if scale < 1e-12:
        raise ValueError('No physical-return contrast; do not claim actor learning')
    return FrozenPrefixBatch(trajectory, tuple(frames3), examples, targets, adv, scale, starts)


def fit_local(critic, optimizer, batch, *, epochs=1, loss_scale=1024., unit=1024., forward=None):
    """fit_prefix_values with the local value/loss. `forward(frame_index, prefix)` may override (compute-isolation arm)."""
    from oran_scheduler.rl.portfolio.prefix_training import initial_prefix
    device = next(critic.parameters()).device
    rows = [(t, initial_prefix(r)) for t, r in enumerate(batch.trajectory.records)] + [(e.tti, e.prefix) for e in batch.examples]
    reports = []
    for _ in range(epochs):
        before = copy.deepcopy(critic.state_dict())
        optimizer.zero_grad(set_to_none=True); total = 0.
        for t, prefix in rows:
            if forward is None:
                frame = batch.frames[t].to(device)
                pred = value(critic, frame, local_prefix(prefix).to(device), unit=unit)
            else:
                pred, frame = forward(t, prefix)
            target = batch.targets[t].to(pred)
            l = loss(pred * loss_scale, target * loss_scale, frame) / len(rows)
            if not torch.isfinite(l): raise ValueError('Nonfinite value loss')
            l.backward(); total += float(l.detach())
        norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite value gradient')
        optimizer.step()
        changed = sum(not torch.equal(before[k], v) for k, v in critic.state_dict().items())
        reports.append(dict(loss=total, gradient_norm=float(norm), changed_parameter_tensors=changed, rows=len(rows)))
    return reports
