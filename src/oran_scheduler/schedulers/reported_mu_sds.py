"""MU-MIMO spatial-domain scheduling from reported CSI: the anchor paper's heuristic comparators.

The Nokia anchor paper (Appendix E) compares its deep schedulers with two classical MU-MIMO schedulers.
Both share one pipeline:

1. Time domain: a PF shortlist of at most 10 candidates (``shortlist_with_required_retries``).
2. Frequency domain: single-user PF puts one UE on each RBG (``reported_su_pf_allocation``).
3. Spatial domain (this module): more UEs are added to each RBG, one at a time, while that is expected
   to pay off.

The two rules for step 3:

- ``'baseline'``: walk the candidates in PF order and add the FIRST one that raises the RBG's estimated
  sum throughput.
- ``'pf_greedy'``: among the candidates that raise the estimated sum throughput, add the one with the
  largest PF sum metric (sum over the RBG's UEs of estimated bits / average throughput).

An RBG stops growing when no candidate qualifies or when it holds ``max_ues`` UEs.

Throughput estimates use only what the gNB knows: the reported CSI (effective channels and the reported
channel snapshot of each RBG), the UEs' measured inter-cell interference, their OLLA back-offs and the
CQI table. They repeat the transmit path of ``freeze_transmitter_from_report``:

- RZF on the reported effective channels, with alpha = layers x (noise + mean measured interference) /
  power and unit-norm columns;
- equal power per layer;
- post-precoder MRC with each UE's own measured interference.

The reported snapshot is one matrix per RBG, so the predicted SINR is the same on every subcarrier and
one subcarrier is evaluated. A UE's rate is the CQI-table efficiency at its rank after its OLLA
back-off, as in ``TemporalRadio.transmit_rates``.

All candidate sets of one step (every RBG still growing x every candidate) are scored in one batched GPU
call.

Difference from the paper: RBGs grow in parallel, one layer at a time, rather than one RBG after another.
The only coupling between RBGs is the buffer check (a UE stops being a candidate once its grants can carry
its unsent bytes), which is therefore updated once per layer step.
"""
from __future__ import annotations

from typing import Callable, Literal

import torch

from oran_scheduler.simulator.phase4_radio_fidelity import quantize_to_cqi_table

SDSMode = Literal['baseline', 'pf_greedy']
MAX_STREAMS_PER_RBG = 16


@torch.no_grad()
def reported_layer_sinr(*, snapshot: torch.Tensor, effective: torch.Tensor, rank: torch.Tensor,
                        interference: torch.Tensor | None, power: float, noise: float,
                        ues: torch.Tensor, rbgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted post-RZF SINR of every layer of N co-scheduled UE sets (before OLLA).

    snapshot [UE, RBG, rx, tx] and effective [UE, RBG, 2, tx] are the reported CSI (batch index
    removed); rank [UE] the rank each UE is sent with (1 or 2); interference [UE, RBG] the measured
    inter-cell interference in W (None = none). ues [N, K] holds physical UE indices (-1 = empty
    member) and rbgs [N] the RBG of each set. Returns (sinr [N, 2K], active [N, 2K]): layer 2k + l is
    local layer l of member k; inactive layers have SINR 0.
    """
    n_sets, k = ues.shape
    device = snapshot.device
    valid = ues >= 0
    u = ues.clamp_min(0)
    r = rbgs[:, None].expand(n_sets, k)
    ue_rank = torch.where(valid, rank[u].long(), 0)                                  # [N, K]
    active = (torch.arange(2, device=device)[None, None, :] < ue_rank[..., None])    # [N, K, 2]
    active = active.reshape(n_sets, 2 * k)
    num_layers = active.sum(1).clamp_min(1)                                           # [N]
    eff = effective[u, r].reshape(n_sets, 2 * k, -1) * active[..., None]              # [N, 2K, tx]
    # Each layer sees its own UE's reported channel.
    h = snapshot[u, r].repeat_interleave(2, dim=1)                                    # [N, 2K, rx, tx]
    if interference is None:
        i_layer = torch.zeros(n_sets, 2 * k, device=device, dtype=snapshot.real.dtype)
    else:
        i_layer = interference[u, r].to(snapshot.real.dtype).repeat_interleave(2, dim=1)
    i_layer = i_layer * active
    disturbance = noise + i_layer.sum(1) / num_layers                                 # [N]
    alpha = num_layers * disturbance / power
    # RZF: V = E^H (E E^H + alpha I)^-1, then unit-norm columns. Empty layers have zero rows, so their
    # columns come out zero and take no power.
    eye = torch.eye(2 * k, device=device, dtype=snapshot.dtype)
    gram = eff @ eff.conj().transpose(1, 2) + alpha[:, None, None].to(snapshot.dtype) * eye
    v = eff.conj().transpose(1, 2) @ torch.linalg.inv(gram)                           # [N, tx, 2K]
    norm = torch.linalg.vector_norm(v, dim=1, keepdim=True)
    w = torch.where(active[:, None, :], v / norm.clamp_min(1e-30), torch.zeros_like(v))
    # Post-precoder MRC per layer, equal power per layer.
    q = h @ w[:, None]                                                                # [N, 2K, rx, 2K]
    desired = torch.diagonal(q, dim1=1, dim2=3).transpose(1, 2)                       # [N, 2K, rx]
    combiner = desired / torch.linalg.vector_norm(desired, dim=-1, keepdim=True).clamp_min(1e-30)
    gain = (torch.einsum('nlr,nlrj->nlj', combiner.conj(), q).abs() ** 2
            * (power / num_layers)[:, None, None])                                    # [N, 2K, 2K]
    own = torch.diagonal(gain, dim1=1, dim2=2)
    others = (gain * active[:, None, :]).sum(-1) - own
    sinr = torch.where(active, own / (others + noise + i_layer), torch.zeros_like(own))
    return sinr, active


@torch.no_grad()
def score_reported_sets(*, snapshot: torch.Tensor, effective: torch.Tensor, rank: torch.Tensor,
                        interference: torch.Tensor | None, backoff_db: torch.Tensor, power: float,
                        noise: float, data_re: torch.Tensor, ues: torch.Tensor,
                        rbgs: torch.Tensor) -> torch.Tensor:
    """Estimated bits of every member of N co-scheduled UE sets.

    Inputs as ``reported_layer_sinr``, plus backoff_db [UE] (OLLA back-offs, dB) and data_re [RBG]
    (data REs per RBG). Returns bits [N, K], 0 for empty members.
    """
    n_sets, k = ues.shape
    valid = ues >= 0
    u = ues.clamp_min(0)
    ue_rank = torch.where(valid, rank[u].long(), 0)
    sinr, active = reported_layer_sinr(snapshot=snapshot, effective=effective, rank=rank,
                                       interference=interference, power=power, noise=noise,
                                       ues=ues, rbgs=rbgs)
    # OLLA back-off, then CQI-table efficiency per UE at its rank.
    sinr = sinr * (10 ** (-backoff_db[u].to(sinr.dtype) / 10)).repeat_interleave(2, dim=1)
    se = (torch.log2(1 + sinr) * active).reshape(n_sets, k, 2).sum(-1)               # [N, K]
    rate = quantize_to_cqi_table(se, ue_rank.clamp_min(1).to(se.dtype))
    return torch.where(valid, rate * data_re[rbgs][:, None], torch.zeros_like(rate))


@torch.no_grad()
def reported_sds(*, mode: SDSMode, first_layer: torch.Tensor, candidates: list[int],
                 candidate_ok: dict[int, bool], edge_ok: torch.Tensor, growable: torch.Tensor,
                 rank: dict[int, int], average: dict[int, float], need_bits: dict[int, float],
                 score: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], max_ues: int = 4,
                 improvement_bits: float = 0.0) -> torch.Tensor:
    """Add co-scheduled UEs to a single-user allocation; returns the [8, RBG] local-UE matrix.

    first_layer [8, RBG]: local UE per user slot and RBG, -1 = unused. Only RBGs with a single UE in
    slot 0 can grow; RBGs holding several UEs (shared MU-MIMO retransmissions) are kept as they are.
    candidates: local UEs in PF order (the shortlist). candidate_ok[u]: may get new data this TTI.
    edge_ok [local UE, RBG]: the UE has a valid CSI report on that RBG. growable [RBG]: the RBG may
    take more UEs (it has a first-layer UE with valid CSI that is not a HARQ retransmission).
    rank[u]: layers u is sent with; average[u]: its PF average throughput; need_bits[u]: bits its
    unsent data needs (inf = no buffer limit). score(ues [N, K] local, rbgs [N]) -> bits [N, K].
    """
    if mode not in ('baseline', 'pf_greedy'):
        raise ValueError(f'Unknown SDS mode {mode!r}')
    if not 1 <= max_ues <= first_layer.shape[0]:
        raise ValueError('max_ues must be between 1 and the number of user slots')
    device = first_layer.device
    num_rbgs = first_layer.shape[1]
    single = (first_layer[0] >= 0) & (first_layer[1:] < 0).all(0)
    sets = {b: [int(first_layer[0, b])] for b in range(num_rbgs) if bool(single[b])}
    if not sets:
        return first_layer.clone()
    # Current estimated bits of every member, per RBG (first layer alone).
    order = sorted(sets)
    bits0 = score(torch.tensor([[sets[b][0]] for b in order], device=device),
                  torch.tensor(order, device=device)).tolist()
    member_bits = {b: [row[0]] for b, row in zip(order, bits0)}
    open_rbgs = {b for b in order if bool(growable[b])}
    for _slot in range(1, max_ues):
        if not open_rbgs:
            break
        allocated: dict[int, float] = {}
        for b, members in sets.items():
            for m, x in zip(members, member_bits[b]):
                allocated[m] = allocated.get(m, 0.0) + x
        pairs = []
        for b in sorted(open_rbgs):
            streams = sum(rank[m] for m in sets[b])
            for c in candidates:
                if (candidate_ok.get(c, False) and c not in sets[b] and bool(edge_ok[c, b])
                        and allocated.get(c, 0.0) < need_bits.get(c, float('inf'))
                        and streams + rank[c] <= MAX_STREAMS_PER_RBG):
                    pairs.append((b, c))
        if not pairs:
            break
        ues = torch.tensor([sets[b] + [c] for b, c in pairs], device=device)
        bits = score(ues, torch.tensor([b for b, _ in pairs], device=device))
        totals = bits.sum(1).tolist()
        avg = torch.tensor([[average[m] for m in row] for row in ues.tolist()], device=bits.device,
                           dtype=bits.dtype)
        pf = (bits / avg).sum(1).tolist()
        bits = bits.tolist()
        best: dict[int, int] = {}
        for i, (b, _c) in enumerate(pairs):       # pairs are in RBG order, candidates in PF order
            if totals[i] <= sum(member_bits[b]) + improvement_bits:
                continue
            if mode == 'baseline':
                best.setdefault(b, i)              # first improving candidate in PF order
            elif b not in best or pf[i] > pf[best[b]]:
                best[b] = i
        for b in list(open_rbgs):
            if b not in best:
                open_rbgs.discard(b)
                continue
            i = best[b]
            sets[b].append(pairs[i][1])
            member_bits[b] = bits[i]
    out = first_layer.clone()
    for b, members in sets.items():
        out[:len(members), b] = torch.tensor(members, device=device)
    return out
