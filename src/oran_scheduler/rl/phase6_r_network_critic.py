"""Architecture R / Slice 3: training-only 21-cell prefix V critic.

Every cell is represented by the independently parameterized, shared-weight
full-pool V64 encoder from Slice 2. Two separate four-head 64-wide attention
blocks communicate via causal, *published* directed inter-cell summaries.
The resulting 21 x 44 values are training baselines, never actor observations.

This does not implement PPO, physical simulation or radio-report generation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from oran_scheduler.rl.phase6_r_critic import (
    RPrefixValueInput, RFullPoolV64, USERS, WIDTH, COMPONENTS,
)

NUM_CELLS = 21
NUM_HEADS = 4
HEAD_WIDTH = WIDTH // NUM_HEADS


@dataclass(frozen=True)
class RPublishedCellLinks:
    """Directed, arrived interference summaries; [receiver, transmitter, feature].

    features: [21,21,4] normalized published link features (zeros for invalid).
    valid: [21,21] bool. An invalid link means 'not reported', NOT 'zero
        interference'. Diagonal is invalid: a cell is not its own neighbor.
    report_tti: report's public arrival/generation timestamp, <= tti_index.
    source_id: must identify a published report stream.

    No contemporaneous true channels or decoded ACK labels are accepted.
    """
    features: torch.Tensor
    valid: torch.Tensor
    report_tti: int
    source_id: str

    def validate(self, *, tti_index: int, device: torch.device) -> None:
        if not isinstance(self.features, torch.Tensor) or self.features.shape != (NUM_CELLS, NUM_CELLS, 4):
            raise ValueError('Cell-link features must have shape [21,21,4]')
        if not self.features.is_floating_point() or self.features.device != device:
            raise ValueError('Cell-link features must be floating on same device')
        if not bool(torch.isfinite(self.features).all()) or bool(((self.features < 0) | (self.features > 1)).any()):
            raise ValueError('Cell-link features must be finite and normalized')
        if not isinstance(self.valid, torch.Tensor) or self.valid.shape != (NUM_CELLS, NUM_CELLS):
            raise ValueError('Cell-link valid mask must have shape [21,21]')
        if self.valid.dtype != torch.bool or self.valid.device != device:
            raise ValueError('Cell-link valid mask must be bool on same device')
        if bool(torch.diagonal(self.valid).any()):
            raise ValueError('Self-interference reports must be invalid')
        if bool((self.features[~self.valid] != 0).any()):
            raise ValueError('Unreported cell links must have zeroed features')
        if type(self.report_tti) is not int or not 0 <= self.report_tti <= tti_index:
            raise ValueError('Only arrived cell-link reports are permitted')
        if not isinstance(self.source_id, str) or not self.source_id.startswith('published:'):
            raise ValueError('Cell-link information requires published provenance')

    def to(self, device: torch.device | str) -> 'RPublishedCellLinks':
        return RPublishedCellLinks(self.features.to(device), self.valid.to(device),
                                  self.report_tti, self.source_id)


@dataclass(frozen=True)
class RJointValueInput:
    """All cells at the same physical TTI and construction stage.

    `cells` are ordered by local cell index, NOT PF shortlist rank. The model
    has no cell-index embeddings, so whole-network reorder is equivariant.
    """
    cells: tuple[RPrefixValueInput, ...]
    links: RPublishedCellLinks
    cell_ids: tuple[int, ...] = tuple(range(NUM_CELLS))

    def validate(self) -> None:
        if len(self.cells) != NUM_CELLS:
            raise ValueError('Exactly 21 local cells are required')
        if (len(self.cell_ids) != NUM_CELLS or
                any(type(i) is not int for i in self.cell_ids) or
                set(self.cell_ids) != set(range(NUM_CELLS))):
            raise ValueError('Cell IDs must be a unique permutation of 0..20')
        first = self.cells[0]
        first.validate()
        tti, stage, device = first.full.tti_index, first.stage, first.full.ue.device
        for c in self.cells[1:]:
            c.validate()
            if c.full.tti_index != tti or c.stage != stage:
                raise ValueError('Cell inputs must share a physical TTI and construction stage')
            if c.full.ue.device != device:
                raise ValueError('Cells and link reports must share a device')
        self.links.validate(tti_index=tti, device=device)

    def to(self, device: torch.device | str) -> 'RJointValueInput':
        return RJointValueInput(tuple(c.to(device) for c in self.cells),self.links.to(device),self.cell_ids)


class _CellRelationalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ln2 = nn.LayerNorm(WIDTH)
        self.ff1 = nn.Linear(WIDTH, 128)
        self.ff2 = nn.Linear(128, WIDTH)
        # Two token types: cell and global. Head-specific learned biases.
        self.typed_bias = nn.Parameter(torch.zeros(2,2,NUM_HEADS))
        # valid bit disambiguates a missing report from a valid measured zero.
        self.link_bias = nn.Linear(5, NUM_HEADS, bias=False)

    def forward(self, x: torch.Tensor, links: RPublishedCellLinks) -> torch.Tensor:
        assert x.shape == (NUM_CELLS+1,WIDTH)
        h = self.ln1(x)
        q,k,v = self.qkv(h).reshape(NUM_CELLS+1,3,NUM_HEADS,HEAD_WIDTH).unbind(1)
        logits = torch.einsum('ihd,jhd->hij',q,k) * (HEAD_WIDTH**-.5)
        types = torch.tensor([0]*NUM_CELLS+[1],device=x.device)
        logits = logits + self.typed_bias[types[:,None],types[None,:]].permute(2,0,1)
        known = links.valid.to(links.features.dtype)
        link_input = torch.cat((links.features,known[:,:,None]),dim=-1)
        logits[:,:NUM_CELLS,:NUM_CELLS] += self.link_bias(link_input).permute(2,0,1)
        weights = torch.softmax(logits,dim=-1)
        z = torch.einsum('hij,jhd->ihd',weights,v).reshape(NUM_CELLS+1,WIDTH)
        x = x + self.proj(z)
        x = x + self.ff2(F.silu(self.ff1(self.ln2(x))))
        return x


class RNetworkV64(nn.Module):
    """Full-pool 21-cell training-only value critic, 21 x (1+40+3) outputs.

    Shared local V64 encoder (40 UE identities per cell), followed by exactly
    two 22-token cell/global attention blocks. Per-UE heads remain equivariant.
    """
    def __init__(self):
        super().__init__()
        self.local = RFullPoolV64()
        self.global_seed = nn.Parameter(torch.zeros(WIDTH))
        self.cell_blocks = nn.ModuleList([_CellRelationalBlock(), _CellRelationalBlock()])
        self.fusion = nn.Linear(2*WIDTH, WIDTH)

    def forward(self, joint: RJointValueInput) -> torch.Tensor:
        joint.validate()
        # Encode all full pools, not just the actor's 10 candidates. Shares
        # parameters across 21 cells, but not across actor vs critic.
        encoded = [self.local._encode(c) for c in joint.cells]
        ue_states = [z[0] for z in encoded]
        local_tokens = torch.stack([z[1] for z in encoded],dim=0)
        global_token = local_tokens.mean(0) + self.global_seed
        tokens = torch.cat((local_tokens,global_token[None,:]),dim=0)
        for block in self.cell_blocks:
            tokens = block(tokens,joint.links)
        fused = local_tokens + F.silu(self.fusion(torch.cat((local_tokens,tokens[:NUM_CELLS]),dim=-1)))
        values=[]
        for i,c in enumerate(joint.cells):
            context=fused[i]
            ue_costs=self.local.ue_cost_head(torch.cat(
                (ue_states[i],context[None,:].expand(USERS,WIDTH)),dim=-1)).squeeze(-1)
            ue_costs=ue_costs*c.full.ue_valid.to(ue_costs.dtype)
            reward=self.local.reward_head(context)
            classes=self.local.class_head(context)
            values.append(torch.cat((reward,ue_costs,classes)))
        output=torch.stack(values)
        assert output.shape==(NUM_CELLS,COMPONENTS)
        return output

    @staticmethod
    def value_mask(joint: RJointValueInput) -> torch.Tensor:
        return torch.stack([RFullPoolV64.value_mask(c) for c in joint.cells])

    @staticmethod
    def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if pred.shape!=(NUM_CELLS,COMPONENTS) or target.shape!=pred.shape or valid.shape!=pred.shape:
            raise ValueError('Joint value/target/mask must have shape [21,44]')
        if valid.dtype!=torch.bool or not bool(torch.isfinite(pred).all()) or not bool(torch.isfinite(target).all()):
            raise ValueError('Joint critic loss requires finite values and boolean mask')
        # Normalizes by the number of real heads rather than padded slots.
        weights=valid.to(pred.dtype)
        return (((pred-target.detach())**2)*weights).sum()/weights.sum().clamp_min(1)
