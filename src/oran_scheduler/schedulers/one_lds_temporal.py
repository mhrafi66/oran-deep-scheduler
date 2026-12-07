"""1LDS, the anchor paper's single-loop deep scheduler, for the temporal world.

The Nokia anchor paper (Kela, Liu, Valcarce, arXiv 2411.08529v3, section 3 and Appendix C) schedules the
frequency and spatial domains with a small MLP actor that runs once per MU-MIMO user layer. Each pass
decides every RBG for that layer: it picks one of the |U| = 10 PF-shortlisted candidates, or "no
allocation". Layer l sees what layers 0..l-1 already allocated.

This module holds the world-independent part:

- the 410-value state of every layer (``K x (5 + 2 x 18)``);
- the action mask;
- the layer loop;
- the PF expert that 1LDS-PPO imitates;
- the per-RBG indicator v_m of the paper's PPO reward.

``TemporalWorld`` supplies the per-cell inputs and a score function; ``one_lds_schedule`` returns the
co-scheduled sets and a per-layer record for training.

State of candidate k, in the paper's order (section 3; normalizers are open reproduction choices):

- R_hat: PF average throughput / the largest among the cell's candidates this TTI.
- h_hat: transmit rank / 2.
- d_hat: RBGs given to k by earlier layers this TTI / 18.
- b_hat: unsent bits / ``buffer_norm_bits`` (default: what the whole band carries in one TTI at the
  top CQI and rank 2), clipped to 1.
- o_hat: wideband CQI as the mean reported rate over the band / the rank-2 top-CQI rate (bits/RE).
- g_hat[m]: sub-band CQI on RBG m, the reported rate / the same normalizer.
- rho[m]: largest precoder cross-correlation between k and the UEs already on RBG m. It uses
  kappa = max_j sum_i |P_k^H P_c|_ij over the reported precoders (the unit-norm rows of the effective
  channels), and is 0 on an empty RBG.

Empty candidate slots are blanked (all zeros), as in the paper.

Mask (paper: no duplicate UE on an RBG, no empty slot), plus the validity rules of our world, which
the MU comparators obey as well:

- the candidate may get new data (eligible, not retrying, has a free HARQ process);
- it has a valid CSI report on the RBG;
- RBGs carrying HARQ retransmissions take no new UE;
- a candidate whose grants from earlier layers already carry its unsent data (with 1.25 headroom) is
  out for later layers.

"No allocation" is always allowed.

The PF expert and v_m both use the PF sum of an RBG: the sum over its UEs of estimated bits / PF
average. The bits are estimated from reported CSI with the same transmit-path model as the MU
comparators (``score_reported_sets``).

- **Expert, per layer:** walk the RBGs in order. On each, take the legal option with the largest PF
  sum (including "no allocation"). Then charge the chosen UE's estimated bits to its buffer, so a UE
  whose data is covered stops competing. At layer 0 this is the buffer-aware single-user PF scheduler.
- **v_m:** -1 if the expert's option on RBG m has a strictly larger PF sum than the agent's option
  ("a greedy search finds a better PF allocation"), otherwise +1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

NUM_CANDIDATES = 10
NUM_RBGS = 18
SE_MAX_BITS_PER_RE = 2 * 7.4063          # top CQI (256QAM table) at rank 2
FEATURES_PER_CANDIDATE = 5 + 2 * NUM_RBGS
STATE_SIZE = NUM_CANDIDATES * FEATURES_PER_CANDIDATE   # 410
NO_ALLOCATION = NUM_CANDIDATES

# score(ues [N, L] candidate indices or -1, cells [N], rbgs [N]) -> estimated bits [N, L]
ScoreFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
# policy(state [C, 410], mask [C, 18, 11]) -> (actions [C, 18], log_prob [C, 18] or None)
PolicyFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]


@dataclass(frozen=True)
class OneLDSLayerRecord:
    """What one layer pass saw and did, for every active cell.

    state [C, 410], mask [C, 18, 11], actions / expert_actions [C, 18] (10 = no allocation),
    log_prob [C, 18] (sampled policy only, else None), indicator [C, 18] (v_m in {-1, +1}),
    decided [C, 18]: the RBG had at least one legal UE. It is False on RBGs held by HARQ
    retransmissions and on RBGs where only "no allocation" was legal.
    gain [C, 18, 11]: change of the RBG's PF sum if that option is taken (0 for "no allocation" and
    for illegal options); the off-policy (SACD / DSACD) reward is built from it.
    """
    state: torch.Tensor
    mask: torch.Tensor
    actions: torch.Tensor
    log_prob: torch.Tensor | None
    expert_actions: torch.Tensor
    indicator: torch.Tensor
    decided: torch.Tensor
    gain: torch.Tensor | None = None


@dataclass(frozen=True)
class OneLDSResult:
    """members [C, 18, layers]: candidate index per RBG and user slot, -1 = unused, packed from slot 0."""
    members: torch.Tensor
    layers: tuple[OneLDSLayerRecord, ...]


def precoder_cross_correlation(effective: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """kappa [C, 18, K, K] between candidates on every RBG, from reported effective channels.

    effective [C, K, 18, 2, tx]: the candidates' effective channel rows; rank [C, K] (0 for empty slots).
    kappa[c, m, k, j] = max over j's layers of the sum over k's layers of |p_k^H p_j|, where p are the
    unit-norm precoder directions (conjugated rows).
    """
    active = torch.arange(2, device=effective.device)[None, None, :] < rank[..., None]       # [C, K, 2]
    norm = torch.linalg.vector_norm(effective, dim=-1, keepdim=True).clamp_min(1e-30)
    p = effective / norm * active[:, :, None, :, None]
    # [C, 18, K(i side), K(j side), 2 (i), 2 (j)]
    g = torch.einsum('ckmit,cvmjt->cmkvij', p.conj(), p).abs()
    return g.sum(-2).amax(-1)


def static_candidate_features(*, average: torch.Tensor, rank: torch.Tensor, unsent_bits: torch.Tensor,
                              rates: torch.Tensor, valid: torch.Tensor, buffer_norm_bits: float
                              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer-independent features: ([C, K, 4] = R_hat, h_hat, b_hat, o_hat; [C, K, 18] = g_hat).

    average [C, K] PF averages, rank [C, K], unsent_bits [C, K] (inf = full buffer), rates [C, K, 18]
    reported bits/RE, valid [C, K] occupied candidate slots.
    """
    avg = torch.where(valid, average, torch.zeros_like(average))
    r_hat = avg / avg.amax(1, keepdim=True).clamp_min(1e-12)
    h_hat = rank.to(avg.dtype) / 2
    b_hat = (unsent_bits / buffer_norm_bits).clamp(0, 1)
    g_hat = (rates / SE_MAX_BITS_PER_RE).clamp(0, 1)
    o_hat = g_hat.mean(-1)
    static = torch.stack([r_hat, h_hat, b_hat, o_hat], -1) * valid[..., None]
    return static, g_hat * valid[..., None]


def layer_state(static: torch.Tensor, subband: torch.Tensor, d_count: torch.Tensor, rho: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
    """[C, 410] state; rho [C, 18, K] (per RBG), d_count [C, K] RBGs from earlier layers."""
    d_hat = d_count.to(static.dtype) / NUM_RBGS
    feats = torch.cat([static[..., :2], d_hat[..., None], static[..., 2:], subband, rho.transpose(1, 2)], -1)
    return (feats * valid[..., None]).reshape(feats.shape[0], -1)


@torch.no_grad()
def score_options(mask: torch.Tensor, members: torch.Tensor, layer: int, score: ScoreFn,
                  average: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PF sum and estimated bits of every legal option of every RBG at one layer.

    mask [C, 18, K + 1] legal options (K = "no allocation"); members [C, 18, layers] the current sets.
    Returns pf [C, 18, K + 1] (PF sum of the RBG's set with the option added, -inf if illegal),
    new_bits [C, 18, K + 1] (estimated bits of the added UE) and gain [C, 18, K + 1] (pf minus the
    PF sum without any addition; 0 where illegal).
    """
    c_n, m_n, k1 = mask.shape
    k_n = k1 - 1
    new_bits = torch.zeros(c_n, m_n, k1, device=mask.device)
    pf = torch.full((c_n, m_n, k1), float('-inf'), device=mask.device)
    idx = mask.nonzero()                                                          # [N, 3] (c, m, j)
    cur = members[idx[:, 0], idx[:, 1], :layer]                                   # [N, layer]
    add = torch.where(idx[:, 2] < k_n, idx[:, 2], -1)[:, None]
    sets = torch.cat([cur, add], 1)                                               # [N, layer + 1]
    bits = score(sets, idx[:, 0], idx[:, 1]).to(pf.dtype)
    avg = average[idx[:, 0, None], sets.clamp_min(0)]
    pf[idx[:, 0], idx[:, 1], idx[:, 2]] = torch.where(sets >= 0, bits / avg, torch.zeros_like(bits)).sum(1)
    new_bits[idx[:, 0], idx[:, 1], idx[:, 2]] = bits[:, -1]
    gain = torch.where(mask, pf - pf[..., k_n:], torch.zeros_like(pf))
    return pf, new_bits, gain


@torch.no_grad()
def one_lds_schedule(*, static: torch.Tensor, subband: torch.Tensor, kappa: torch.Tensor,
                     valid: torch.Tensor, candidate_ok: torch.Tensor, edge_ok: torch.Tensor,
                     reserved: torch.Tensor, need_bits: torch.Tensor, average: torch.Tensor,
                     score: ScoreFn, policy: PolicyFn, layers: int = 4, with_expert: bool = True,
                     follow_expert: bool = False) -> OneLDSResult:
    """Run the 1LDS layer loop for C cells at once.

    static [C, K, 4], subband [C, K, 18] from ``static_candidate_features``; kappa [C, 18, K, K];
    valid [C, K] occupied slots; candidate_ok [C, K] may get new data; edge_ok [C, K, 18] valid CSI;
    reserved [C, 18] RBGs held by retransmissions; need_bits [C, K] bits the unsent data needs (inf =
    no limit); average [C, K] PF averages (> 0). ``with_expert=False`` skips the expert and v_m
    (evaluation runs). ``follow_expert=True`` executes the PF expert's actions instead of the policy's,
    to evaluate the expert as a scheduler.
    """
    c_n, k_n = valid.shape
    device = static.device
    members = torch.full((c_n, NUM_RBGS, layers), -1, dtype=torch.long, device=device)
    count = torch.zeros(c_n, NUM_RBGS, dtype=torch.long, device=device)
    d_count = torch.zeros(c_n, k_n, dtype=torch.long, device=device)
    remaining = need_bits.clone()
    records = []
    arange_k = torch.arange(k_n, device=device)
    for layer in range(layers):
        in_set = (members[..., :, None] == arange_k).any(2)                     # [C, 18, K]
        rho = (kappa * in_set[:, :, None, :]).amax(-1)                            # [C, 18, K]
        state = layer_state(static, subband, d_count, rho, valid)
        mask = torch.zeros(c_n, NUM_RBGS, k_n + 1, dtype=torch.bool, device=device)
        can = (valid & candidate_ok & (remaining > 0))[:, None, :]
        mask[..., :k_n] = can & edge_ok.transpose(1, 2) & ~in_set & ~reserved[..., None]
        mask[..., k_n] = True
        # Score every legal option of every RBG: the current set plus candidate j (j = K: nothing added).
        # Always scored: the agent's own estimated bits drive the buffer filter of later layers.
        pf, new_bits, gain = score_options(mask, members, layer, score, average)
        if with_expert or follow_expert:
            expert = torch.full((c_n, NUM_RBGS), k_n, dtype=torch.long, device=device)
            budget = remaining.clone()
            for m in range(NUM_RBGS):
                ok = mask[:, m].clone()
                ok[:, :k_n] &= budget > 0
                choice = torch.where(ok, pf[:, m], torch.full_like(pf[:, m], float('-inf'))).argmax(1)
                expert[:, m] = choice
                picked = choice < k_n
                spent = new_bits[:, m].gather(1, choice[:, None]).squeeze(1)
                rows = picked.nonzero().squeeze(1)
                budget[rows, choice[rows]] -= spent[rows]
        if follow_expert:                    # the PF expert itself schedules (diagnostic baseline)
            actions, log_prob = expert.clone(), None
        else:
            actions, log_prob = policy(state, mask)
        actions = torch.where(reserved, torch.full_like(actions, k_n), actions)
        if bool((~mask.gather(2, actions[..., None]).squeeze(2)).any()):
            raise RuntimeError('Policy chose a masked action')
        agent_pf = pf.gather(2, actions[..., None]).squeeze(2)
        if with_expert or follow_expert:
            expert_pf = pf.gather(2, expert[..., None]).squeeze(2)
            indicator = torch.where(expert_pf > agent_pf * (1 + 1e-6) + 1e-12, -1.0, 1.0)
        else:
            expert = actions.clone()
            indicator = torch.ones(c_n, NUM_RBGS, device=device)
        records.append(OneLDSLayerRecord(state=state, mask=mask, actions=actions, log_prob=log_prob,
                                         expert_actions=expert, indicator=indicator,
                                         decided=mask[..., :k_n].any(-1), gain=gain))
        # Execute the agent's choice.
        chosen = actions < k_n
        cells, rbgs = chosen.nonzero(as_tuple=True)
        ue = actions[cells, rbgs]
        members[cells, rbgs, count[cells, rbgs]] = ue
        count[cells, rbgs] += 1
        d_count.index_put_((cells, ue), torch.ones_like(ue), accumulate=True)
        spent = new_bits[cells, rbgs, ue]
        remaining.index_put_((cells, ue), -spent, accumulate=True)
    return OneLDSResult(members=members, layers=tuple(records))


def layer_rewards(record: OneLDSLayerRecord, layer: int, geomean_ratio: torch.Tensor,
                  pairing_scale: float = 0.2) -> torch.Tensor:
    """The paper's PPO reward of one layer pass, reduced over RBGs: [C].

    r_{m,l} = P * v_m for the first layer and k * v_m for later layers (k = 0.2), with P = G / G_max
    (geomean_ratio [C]). The joint reward of a layer is the mean over the RBGs that had a choice.
    """
    scale = geomean_ratio if layer == 0 else torch.full_like(geomean_ratio, pairing_scale)
    r = record.indicator * record.decided
    return scale * r.sum(1) / record.decided.sum(1).clamp_min(1)


def pf_increment_reward(gain: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor,
                        decided: torch.Tensor, cell_dims: int = 1) -> torch.Tensor:
    """The paper's off-policy reward (Appendix D) for every decision; same shape as ``actions``.

    The instantaneous PF-metric increment of the taken option (``gain``, the change of the RBG's PF
    sum), divided per cell and TTI by the largest increment any legal UE offered, then clipped to
    [-1, 1]. "No allocation" earns +1 if every legal UE would have lowered the PF sum, otherwise -1.
    Undecided RBGs (no legal UE) get 0.

    gain / mask: [C, ..., 11]; actions / decided: [C, ...]. The leading ``cell_dims`` dimensions index
    one cell and TTI; normalization runs over the rest.
    """
    k_n = gain.shape[-1] - 1
    cand_gain = torch.where(mask[..., :k_n], gain[..., :k_n], torch.full_like(gain[..., :k_n], float('-inf')))
    best = cand_gain.amax(-1)                                                     # [C, ...]
    flat = best.flatten(cell_dims)
    scale = torch.where(torch.isfinite(flat), flat, torch.zeros_like(flat)).amax(-1).clamp_min(1e-12)
    scale = scale.reshape(scale.shape + (1,) * (best.ndim - cell_dims))
    taken = gain.gather(-1, actions[..., None]).squeeze(-1)
    r = (taken / scale).clamp(-1, 1)
    none = actions == k_n
    r = torch.where(none, torch.where(best < 0, 1.0, -1.0), r)
    return torch.where(decided, r, torch.zeros_like(r))


class OneLDSPolicy:
    """The 1LDS actor as ``TemporalWorld.policy_step('LDS1', policy)`` uses it.

    actor: a ``OneLDSPPOActor`` (2 x 32 MLP, 410 -> 18 x 11). ``greedy=True`` takes the arg-max action
    per RBG (the paper's inference mode), otherwise actions are sampled (PPO training).
    ``with_expert`` computes the PF expert labels and reward indicators (training only).
    After every step, ``last`` holds the layer records (see ``TemporalWorld._lds_allocations``).
    """

    def __init__(self, actor, *, greedy: bool, with_expert: bool | None = None,
                 buffer_norm_bits: float | None = None, follow_expert: bool = False):
        self.actor = actor
        self.follow_expert = follow_expert      # schedule with the PF expert (actor unused)
        self.greedy = greedy
        self.with_expert = (not greedy) if with_expert is None else with_expert
        self.buffer_norm_bits = buffer_norm_bits
        self.last = None

    @torch.no_grad()
    def act(self, state: torch.Tensor, mask: torch.Tensor):
        if self.greedy:
            return self.actor.deterministic_actions(state=state, action_mask=mask), None
        out = self.actor.sample_actions(state=state, action_mask=mask)
        return out.actions, out.log_prob_by_rbg
