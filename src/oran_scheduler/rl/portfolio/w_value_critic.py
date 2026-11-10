"""W v0.8: causal full-pool 21-cell, 44-component value learning.

Training-only first acceptance of the Phase-IV V64 critic contract. The
compact public features are derived ONLY from Phase4CausalTensors before the
physical barrier; never from true H, current decode outcomes, or future ACKs.
All 40 admitted slots and 21 cells remain in the value tensor, irrespective of
PF shortlisting or whether a cell emitted a policy action. This is a bounded
critic, not a validated reproduction of the final Phase-IV V64 architecture.

The final scalar reward and 43 constraint costs remain in their original units.
A fixed target scale in the *loss* improves numerical conditioning only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import math

import torch
from torch import nn
from torch.nn import functional as F

from oran_scheduler.simulator.phase4_training_world import Phase4WorldState
from .physical_trajectory import NUM_CELLS, COMPONENTS

NUM_UES = 40
UE_DIM = 49  # ue16 + packet14 + history6 + edge8 + pair4 + eligible1
NUM_RBGS = 18


@dataclass(frozen=True)
class WCausalValueFrame:
    tti_index: int
    ue_features: torch.Tensor  # [21,40,49] detached CPU public summaries
    ue_valid: torch.Tensor     # [21,40] original admitted identities
    rbg_features: torch.Tensor  # [21,18,6]
    global_features: torch.Tensor  # [21,12]

    def validate(self):
        if type(self.tti_index) is not int or self.tti_index < 0:
            raise ValueError('Invalid physical predecision TTI')
        expected = (
            (self.ue_features, (NUM_CELLS, NUM_UES, UE_DIM), torch.float32),
            (self.ue_valid, (NUM_CELLS, NUM_UES), torch.bool),
            (self.rbg_features, (NUM_CELLS, NUM_RBGS, 6), torch.float32),
            (self.global_features, (NUM_CELLS, 12), torch.float32),
        )
        for x, shape, dtype in expected:
            if x.shape != shape or x.dtype != dtype or x.device.type != 'cpu':
                raise ValueError('W value frame shape, dtype or device mismatch')
            if x.is_floating_point() and not bool(torch.isfinite(x).all()):
                raise ValueError('Nonfinite causal W value feature')


@dataclass(frozen=True)
class WCausalValueBatch:
    ue_features: torch.Tensor  # [T,21,40,49]
    ue_valid: torch.Tensor
    rbg_features: torch.Tensor
    global_features: torch.Tensor

    def to(self, device):
        return WCausalValueBatch(*(x.to(device=device) for x in (
            self.ue_features, self.ue_valid, self.rbg_features,
            self.global_features,
        )))

    @property
    def physical_ttis(self):
        return self.ue_features.shape[0]


def _masked_average(data, mask, dim):
    weight = mask.to(data.dtype)
    return (data * weight.unsqueeze(-1)).sum(dim=dim) / weight.sum(dim=dim).clamp_min(1).unsqueeze(-1)


@torch.no_grad()
def capture_w_causal_value_frame(states: Mapping[int, Phase4WorldState]) -> WCausalValueFrame:
    """Capture ALL 21 cells from the public pre-TTI network state.

    Compact packet/history/edge/pair summaries retain valid masks. No current
    hidden H, packet outcome, or future time index is accepted as input.
    """
    if set(states) != set(range(NUM_CELLS)):
        raise ValueError('W critic requires all 21 simultaneous public cell states')
    times = {state.tti_index for state in states.values()}
    if len(times) != 1:
        raise ValueError('Cross-cell public clocks are inconsistent')
    tti = next(iter(times))
    ues, masks, rbgs, globals_ = [], [], [], []
    for cid in range(NUM_CELLS):
        state = states[cid]
        full = state.tensors
        if full.tti_index != tti:
            raise ValueError('Causal tensor/physical clock mismatch')
        # Work only with the public tensor contract, not private state fields.
        ue = full.ue.detach().to('cpu', dtype=torch.float32)
        valid = full.ue_valid.detach().to('cpu', dtype=torch.bool)
        eligible = full.eligible.detach().to('cpu', dtype=torch.bool)
        packet = full.packet.detach().to('cpu', dtype=torch.float32)
        packet_valid = full.packet_valid.detach().to('cpu', dtype=torch.bool)
        hist = full.history.detach().to('cpu', dtype=torch.float32)
        hist_valid = full.history_valid.detach().to('cpu', dtype=torch.bool)
        edges = full.edge.detach().to('cpu', dtype=torch.float32)
        edge_valid = full.edge_valid.detach().to('cpu', dtype=torch.bool)
        pair = full.pair.detach().to('cpu', dtype=torch.float32)
        rbg = full.rbg.detach().to('cpu', dtype=torch.float32)
        glob = full.global_features.detach().to('cpu', dtype=torch.float32)
        if (ue.shape != (40,16) or valid.shape != (40,) or eligible.shape != (40,)
            or packet.shape != (40,4,14) or packet_valid.shape != (40,4)
            or hist.shape != (40,8,6) or hist_valid.shape != (40,8)
            or edges.shape != (40,18,8) or edge_valid.shape != (40,18)
            or pair.shape != (18,40,40,4) or rbg.shape != (18,6)
            or glob.shape != (12,)):
            raise ValueError('Unrecognized Phase-IV causal tensor schema')
        if bool((eligible & ~valid).any()) or bool((edge_valid & ~valid[:, None]).any()):
            raise ValueError('Invalid eligible/report edge outside admitted pool')
        packet_mean = _masked_average(packet, packet_valid, 1)
        history_mean = _masked_average(hist, hist_valid, 1)
        edge_mean = _masked_average(edges, edge_valid, 1)
        # A UE's reported pair context is pooled only over simultaneously
        # valid, *different* partners, never padded users / unknown reports.
        e = edge_valid.T
        pair_mask = e[:, :, None] & e[:, None, :]
        pair_mask &= ~torch.eye(NUM_UES, dtype=torch.bool)[None]
        pair_count = pair_mask.sum(dim=(0,2)).clamp_min(1)
        pair_mean = (pair * pair_mask.unsqueeze(-1)).sum(dim=(0,2)) / pair_count[:, None]
        per_ue = torch.cat((ue, packet_mean, history_mean, edge_mean,
                            pair_mean, eligible.float().unsqueeze(-1)), dim=-1)
        per_ue = per_ue.masked_fill(~valid[:, None], 0.).contiguous().clone()
        ues.append(per_ue)
        masks.append(valid.clone())
        rbgs.append(rbg.contiguous().clone())
        globals_.append(glob.contiguous().clone())
    frame = WCausalValueFrame(
        tti_index=tti, ue_features=torch.stack(ues), ue_valid=torch.stack(masks),
        rbg_features=torch.stack(rbgs), global_features=torch.stack(globals_),
    )
    frame.validate()
    return frame


def stack_w_causal_value_frames(frames: Sequence[WCausalValueFrame]) -> WCausalValueBatch:
    if not frames:
        raise ValueError('Cannot value an empty physical trajectory')
    for t, frame in enumerate(frames):
        frame.validate()
        if frame.tti_index != t:
            raise ValueError('Missing/duplicate causal predecision value frame')
    return WCausalValueBatch(*(
        torch.stack([getattr(f, name) for f in frames])
        for name in ('ue_features', 'ue_valid', 'rbg_features', 'global_features')
    ))


class _CellAttentionBlock(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,width))

    def forward(self, x):
        a = self.norm1(x)
        x = x + self.attn(a,a,a,need_weights=False)[0]
        return x + self.ffn(self.norm2(x))


class WFullPoolNetworkValue(nn.Module):
    """One [T,21,44] causal predecision value, with cross-cell attention.

    The full original 40-user admission mask is never replaced by the PF
    shortlist. This bounded first-pass V64-like model is training-only and
    intentionally initializes to zero for a safe cold start.
    """
    def __init__(self, scale=1024.0):
        super().__init__()
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Value training scale must be positive')
        self.scale = float(scale)
        self.ue_net = nn.Sequential(nn.Linear(UE_DIM,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.ue_norm = nn.LayerNorm(64)
        self.ue_attention = nn.MultiheadAttention(64,4,batch_first=True)
        self.rbg_net = nn.Sequential(nn.Linear(6,64),nn.SiLU())
        self.global_net = nn.Sequential(nn.Linear(12,64),nn.SiLU())
        self.cell_net = nn.Sequential(nn.Linear(256,64),nn.SiLU())
        self.attention = nn.ModuleList([_CellAttentionBlock(),_CellAttentionBlock()])
        self.value_head = nn.Linear(64, COMPONENTS)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, batch: WCausalValueBatch):
        if not isinstance(batch, WCausalValueBatch):
            raise TypeError('W requires assembled causal 21-cell value features')
        x = batch.ue_features
        valid = batch.ue_valid
        rbg = batch.rbg_features
        glob = batch.global_features
        if (x.ndim != 4 or x.shape[1:] != (21,40,UE_DIM)
            or valid.shape != x.shape[:-1] or valid.dtype != torch.bool
            or rbg.shape != (len(x),21,18,6) or glob.shape != (len(x),21,12)):
            raise ValueError('W full-pool critic input shapes invalid')
        if not all(bool(torch.isfinite(t).all()) for t in (x,rbg,glob)):
            raise ValueError('Nonfinite W critic input')
        u = self.ue_net(x)
        # Full 40-UE *relational* value context, independently per physical
        # cell. A completely empty cell uses a dummy unmasked key only for
        # attention numerical stability; it remains fully masked in pooling.
        n_t, n_c = u.shape[:2]
        flat = u.reshape(n_t*n_c,NUM_UES,64)
        padding = (~valid).reshape(n_t*n_c,NUM_UES).clone()
        all_padded = padding.all(-1)
        padding[all_padded,0] = False
        z = self.ue_norm(flat)
        flat = flat + self.ue_attention(z,z,z,key_padding_mask=padding,need_weights=False)[0]
        u = flat.reshape(n_t,n_c,NUM_UES,64)
        ue_mean = _masked_average(u, valid, 2)
        ue_max = u.masked_fill(~valid[...,None], torch.finfo(u.dtype).min).amax(dim=2)
        ue_max = torch.where(valid.any(dim=2)[...,None],ue_max,torch.zeros_like(ue_max))
        rb = self.rbg_net(rbg).mean(dim=2)
        g = self.global_net(glob)
        cells = self.cell_net(torch.cat((ue_mean,ue_max,rb,g),dim=-1))
        for block in self.attention:
            cells = block(cells)
        return self.value_head(cells) / self.scale


@dataclass(frozen=True)
class WValueUpdateResult:
    loss_before: float
    loss_after: float
    gradient_norm: float
    changed_parameter_tensors: int
    causal_world_ttis: int
    outputs_per_cell: int = COMPONENTS
    num_cells: int = NUM_CELLS
    target_source: str = 'physical feedback/frozen-critic component GAE'


def train_w_causal_value_once(*,critic: WFullPoolNetworkValue,
                              optimizer: torch.optim.Optimizer,
                              frames: WCausalValueBatch,
                              component_value_targets: torch.Tensor,
                              max_grad_norm: float=1.0) -> WValueUpdateResult:
    """One supervised value step using *only* real completed-cohort GAE labels.

    The frozen pre-rollout baseline is supplied separately to the caller.
    Critic is trained AFTER those values are snapshotted, not used to
    retroactively rewrite the on-policy behavior's advantage labels.
    """
    if not isinstance(critic, WFullPoolNetworkValue):
        raise TypeError('Wrong critic family for W')
    if not isinstance(frames, WCausalValueBatch):
        raise TypeError('Invalid causal W critic frames')
    if component_value_targets.shape != (frames.physical_ttis,21,44):
        raise ValueError('Need real [physical_TTIs,21,44] component targets')
    if not bool(torch.isfinite(component_value_targets).all()):
        raise ValueError('Nonfinite component value targets')
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('Invalid W critic gradient clipping')
    device = next(critic.parameters()).device
    label = component_value_targets.detach().to(device=device,dtype=torch.float32)
    frames = frames.to(device)
    before = {name: p.detach().clone() for name,p in critic.named_parameters()}
    critic.train()
    optimizer.zero_grad(set_to_none=True)
    pred = critic(frames)
    loss = F.mse_loss(pred * critic.scale, label * critic.scale)
    if not bool(torch.isfinite(loss)):
        raise ValueError('Nonfinite physical value loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(critic.parameters(),max_grad_norm)
    if not bool(torch.isfinite(norm)) or float(norm) <= 0:
        raise ValueError('W critic has no physical-target gradient')
    optimizer.step()
    changed = sum(not torch.equal(before[name],p.detach()) for name,p in critic.named_parameters())
    if not changed:
        raise RuntimeError('W critic weights unchanged')
    with torch.no_grad():
        after = F.mse_loss(critic(frames) * critic.scale, label * critic.scale)
    return WValueUpdateResult(float(loss.detach()),float(after.detach()),
                              float(norm.detach()),changed,frames.physical_ttis)
