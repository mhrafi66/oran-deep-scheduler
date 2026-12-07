"""2LDS, the anchor paper's double-loop deep scheduler, for the temporal world.

2LDS (paper section 3, Table "2LDS") runs its actor once per user layer AND per RBG: |L| x 18 forward
passes per TTI. Each pass picks one of the |U| = 10 shortlisted candidates for one RBG, or "no
allocation". Inside a layer the RBGs are decided one after another, so each decision sees the grants
made just before it.

State of one decision (81 values = 10 x 8 + 1). Per candidate k:

1. R_hat;
2. h_hat;
3. d_hat: RBGs k holds so far this TTI / 18;
4. b_hat;
5. o_hat;
6. g_hat on this RBG;
7. rho_max: the 1LDS cross-correlation on this RBG;
8. rho_mean: the mean precoder cross-correlation with the UEs already on this RBG (the paper's 8th
   feature).

Plus one global value: the number of UEs already on this RBG / 8 (8 = the paper's evaluation |L|, so
the value stays in [0, 1] when a model trained with 4 layers runs with 8).

Features, normalizers, masks and the score model are those of 1LDS (``one_lds_temporal``). The buffer
filter is exact here: a candidate is out as soon as its grants so far carry its unsent data. The PF sums
of all options of a layer are computed once per layer: an RBG's set changes only when that RBG is
decided, so they do not depend on the order.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from oran_scheduler.schedulers.one_lds_temporal import NUM_RBGS, ScoreFn, score_options

TWO_LDS_FEATURES_PER_CANDIDATE = 8
TWO_LDS_STATE_SIZE = 10 * TWO_LDS_FEATURES_PER_CANDIDATE + 1     # 81
EVAL_MAX_LAYERS = 8


@dataclass(frozen=True)
class TwoLDSResult:
    """members [C, 18, layers]; per decision (cell, layer, RBG): state [C, L, 18, 81], mask [..., 11],
    actions [C, L, 18] (10 = no allocation), log_prob (sampled policy only), gain [..., 11] (PF-sum
    change per option), decided [C, L, 18] (at least one legal UE)."""
    members: torch.Tensor
    state: torch.Tensor
    mask: torch.Tensor
    actions: torch.Tensor
    log_prob: torch.Tensor | None
    gain: torch.Tensor
    decided: torch.Tensor


@torch.no_grad()
def two_lds_schedule(*, static: torch.Tensor, subband: torch.Tensor, kappa: torch.Tensor,
                     valid: torch.Tensor, candidate_ok: torch.Tensor, edge_ok: torch.Tensor,
                     reserved: torch.Tensor, need_bits: torch.Tensor, average: torch.Tensor,
                     score: ScoreFn, policy, layers: int = 4) -> TwoLDSResult:
    """Run the 2LDS double loop for C cells at once; inputs as ``one_lds_schedule``.

    policy(state [C, 81], mask [C, 11]) -> (actions [C], log_prob [C] or None).
    """
    c_n, k_n = valid.shape
    dev = static.device
    members = torch.full((c_n, NUM_RBGS, layers), -1, dtype=torch.long, device=dev)
    count = torch.zeros(c_n, NUM_RBGS, dtype=torch.long, device=dev)
    d_count = torch.zeros(c_n, k_n, dtype=torch.long, device=dev)
    remaining = need_bits.clone()
    states = torch.zeros(c_n, layers, NUM_RBGS, TWO_LDS_STATE_SIZE, device=dev)
    masks = torch.zeros(c_n, layers, NUM_RBGS, k_n + 1, dtype=torch.bool, device=dev)
    actions = torch.full((c_n, layers, NUM_RBGS), k_n, dtype=torch.long, device=dev)
    log_probs = torch.zeros(c_n, layers, NUM_RBGS, device=dev)
    gains = torch.zeros(c_n, layers, NUM_RBGS, k_n + 1, device=dev)
    sampled = False
    arange_k = torch.arange(k_n, device=dev)
    rows_all = torch.arange(c_n, device=dev)
    for layer in range(layers):
        in_set = (members[..., :, None] == arange_k).any(2)                     # [C, 18, K]
        base = torch.zeros(c_n, NUM_RBGS, k_n + 1, dtype=torch.bool, device=dev)
        base[..., :k_n] = ((valid & candidate_ok)[:, None, :] & edge_ok.transpose(1, 2) & ~in_set
                           & ~reserved[..., None])
        base[..., k_n] = True
        _pf, new_bits, gain = score_options(base, members, layer, score, average)
        kap = kappa * in_set[:, :, None, :]                                       # [C, 18, K, K]
        rho_max = kap.amax(-1)
        rho_mean = kap.sum(-1) / in_set.sum(-1, keepdim=True).clamp_min(1)       # [C, 18, K]
        for m in range(NUM_RBGS):
            mask = base[:, m].clone()
            mask[:, :k_n] &= remaining > 0
            d_hat = d_count.to(static.dtype) / NUM_RBGS
            feats = torch.cat([static[..., :2], d_hat[..., None], static[..., 2:], subband[:, :, m:m + 1],
                               rho_max[:, m, :, None], rho_mean[:, m, :, None]], -1) * valid[..., None]
            state = torch.cat([feats.reshape(c_n, -1), count[:, m:m + 1].to(static.dtype) / EVAL_MAX_LAYERS], 1)
            a, lp = policy(state, mask)
            a = torch.where(reserved[:, m], torch.full_like(a, k_n), a)
            if bool((~mask[rows_all, a]).any()):
                raise RuntimeError('Policy chose a masked action')
            states[:, layer, m], masks[:, layer, m], actions[:, layer, m] = state, mask, a
            gains[:, layer, m] = torch.where(mask, gain[:, m], torch.zeros_like(gain[:, m]))
            if lp is not None:
                log_probs[:, layer, m] = lp
                sampled = True
            rows = (a < k_n).nonzero().squeeze(1)
            ue = a[rows]
            members[rows, m, count[rows, m]] = ue
            count[rows, m] += 1
            d_count[rows, ue] += 1
            remaining[rows, ue] -= new_bits[rows, m, ue]
    return TwoLDSResult(members=members, state=states, mask=masks, actions=actions,
                        log_prob=log_probs if sampled else None, gain=gains, decided=masks[..., :k_n].any(-1))


class TwoLDSActor(nn.Module):
    """The paper's 2LDS actor: 2 x 32 ReLU MLP, 81 -> 11 logits (10 candidates + no allocation)."""

    def __init__(self, state_size: int = TWO_LDS_STATE_SIZE, hidden: int = 32, actions: int = 11):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_size, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                     nn.ReLU(), nn.Linear(hidden, actions))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)

    def masked_logits(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.forward(state).masked_fill(~mask, float('-inf'))


class TwoLDSPolicy:
    """The 2LDS actor as ``TemporalWorld.policy_step('LDS2', policy)`` uses it (greedy = arg-max)."""

    design = '2LDS'

    def __init__(self, actor: TwoLDSActor, *, greedy: bool, buffer_norm_bits: float | None = None):
        self.actor = actor
        self.greedy = greedy
        self.buffer_norm_bits = buffer_norm_bits
        self.with_expert = False
        self.follow_expert = False
        self.last = None

    @torch.no_grad()
    def act(self, state: torch.Tensor, mask: torch.Tensor):
        logits = self.actor.masked_logits(state, mask)
        if self.greedy:
            return logits.argmax(-1), None
        dist = Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a)
