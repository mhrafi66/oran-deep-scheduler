"""Full-pool E64 value and joint-Q models for the integrated training path.

Public tensors are retained without packet/time/frequency averaging. A prefix
contains only choices preceding the next action in (cell, native-stage) order.
The whole 21x44 value is recomputed at that prefix, including other cells.
These models intentionally do not load the old compressed W/X checkpoints.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import math
import torch
from torch import nn
from torch.nn import functional as F

from oran_scheduler.rl.phase6_r_actor import REncoderE64
from oran_scheduler.rl.phase6_r_critic import _FullRelationalBlock
from oran_scheduler.rl.phase6_r_network_critic import _CellRelationalBlock, RPublishedCellLinks
from .physical_trajectory import _tree_copy


@dataclass(frozen=True)
class PublicWorldFrame:
    cells: tuple
    links: RPublishedCellLinks

    def validate(self):
        if len(self.cells) != 21 or len({c.tti_index for c in self.cells}) != 1:
            raise ValueError('Full synchronized 21-cell public frame required')
        for c in self.cells:
            # Warmup and silent cells have explicitly missing radio reports.
            # Their ledger/history rows must still be valued; never fabricate CSI.
            if c.radio_source_id is not None:
                c.require_radio()
            elif bool(c.edge_valid.any()):
                raise ValueError('Valid radio edges without published provenance')
            if c.ue.shape != (40,16):
                raise ValueError('Value/Q model cannot consume a shortlist')
        self.links.validate(tti_index=self.cells[0].tti_index, device=self.cells[0].ue.device)

    def to(self, device):
        return _tree_copy(self, device)


def capture_public_frame(states, links=None):
    if set(states) != set(range(21)):
        raise ValueError('All 21 cells required')
    if links is None:
        # Missing link reports are explicit, never guessed from private H.
        links = RPublishedCellLinks(torch.zeros(21,21,4), torch.zeros(21,21,dtype=torch.bool),
                                    states[0].tti_index, 'published:unavailable-cell-links')
    frame = _tree_copy(PublicWorldFrame(tuple(states[c].tensors for c in range(21)), links))
    frame.validate()
    return frame


@dataclass(frozen=True)
class ConstructionPrefix:
    incidence: torch.Tensor  # [21,18,40]
    stopped: torch.Tensor    # [21,18]
    selected: torch.Tensor   # [21,40], T subset or fixed shortlist
    targeted: torch.Tensor   # [21,40], X goals already chosen
    goal_depth: torch.Tensor # [21,40], one-hot identity via UE axis, depth/4
    position: torch.Tensor   # [21,4]: stage fraction, selector/goal/bundle/residual flags encoded by caller

    @classmethod
    def empty(cls, device='cpu'):
        return cls(torch.zeros(21,18,40,dtype=torch.bool,device=device),
                   torch.zeros(21,18,dtype=torch.bool,device=device),
                   torch.zeros(21,40,dtype=torch.bool,device=device),
                   torch.zeros(21,40,dtype=torch.bool,device=device),
                   torch.zeros(21,40,device=device), torch.zeros(21,4,device=device))

    def to(self, device):
        return _tree_copy(self, device)

    def clone(self):
        return self.to(self.incidence.device)


class _AllocationBlock(_FullRelationalBlock):
    def __init__(self):
        super().__init__(action_conditioned=True)


class NetworkRepresentation(nn.Module):
    def __init__(self, *, conditioned):
        super().__init__()
        self.encoder = REncoderE64()
        self.conditioned = conditioned
        if conditioned:
            self.ue_prefix = nn.Linear(5,64)
            self.band_prefix = nn.Linear(3,64)
            self.position = nn.Linear(4,64)
            self.action_blocks = nn.ModuleList([_AllocationBlock(),_AllocationBlock()])
        self.pool_score = nn.Linear(64,1)
        self.cell_blocks = nn.ModuleList([_CellRelationalBlock(),_CellRelationalBlock()])
        self.global_seed = nn.Parameter(torch.zeros(64))

    def forward(self, frame, prefix=None):
        frame.validate()
        if self.conditioned and prefix is None:
            raise ValueError('An explicit predecision prefix is required')
        users, cells = [], []
        for cid, full in enumerate(frame.cells):
            u,b,g = self.encoder(full)
            valid = torch.cat((full.ue_valid,torch.ones(19,dtype=torch.bool,device=u.device)))
            x = torch.cat((u,b,g[None]),0)
            if self.conditioned:
                inc = prefix.incidence[cid].to(u.dtype)
                rank = torch.where(full.ue[:,12] >= .5,1.,(full.ue[:,10]*2).round().clamp(1,2))
                up = torch.stack((inc.sum(0)/18,prefix.selected[cid],prefix.targeted[cid],
                                  prefix.goal_depth[cid],full.eligible),-1).to(u.dtype)
                bp = torch.stack((inc.sum(1)/8,(inc*rank[None]).sum(1)/16,
                                  prefix.stopped[cid]),-1).to(u.dtype)
                x = x + torch.cat((self.ue_prefix(up),self.band_prefix(bp),
                                    self.position(prefix.position[cid])[None]),0)
                example = SimpleNamespace(full=full,incidence=prefix.incidence[cid])
                for block in self.action_blocks:
                    x = block(x,valid,example)
            scores = self.pool_score(x).squeeze(-1).masked_fill(~valid,-torch.inf)
            cells.append((scores.softmax(0)[:,None]*x).sum(0))
            users.append(x[:40])
        local = torch.stack(cells)
        network = torch.cat((local,(local.mean(0)+self.global_seed)[None]),0)
        for block in self.cell_blocks:
            network = block(network,frame.links)
        return torch.stack(users), local+network[:21], network[-1]


class FullPoolNetworkValue(nn.Module):
    def __init__(self, *, conditioned=False):
        super().__init__()
        self.representation = NetworkRepresentation(conditioned=conditioned)
        self.ue_cost = nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))
        self.reward = nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,1))
        self.classes = nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,3))

    def forward(self, frame, prefix=None):
        u,c,_ = self.representation(frame,prefix)
        mask = torch.stack([x.ue_valid for x in frame.cells])
        costs = self.ue_cost(torch.cat((u,c[:,None].expand(-1,40,-1)),-1)).squeeze(-1)*mask
        return torch.cat((self.reward(c),costs,self.classes(c)),-1)

    @staticmethod
    def loss(prediction,target,frame):
        mask = torch.cat((torch.ones(21,1,dtype=torch.bool,device=prediction.device),
                          torch.stack([c.ue_valid for c in frame.cells]),
                          torch.ones(21,3,dtype=torch.bool,device=prediction.device)),-1)
        return ((prediction-target.detach()).square()*mask).sum()/mask.sum()


def relabel_frame(frame, duals):
    """Rebuild current multiplier features; raw replay feedback is unchanged."""
    if duals.shape != (21,43) or not torch.isfinite(duals).all() or (duals<0).any():
        raise ValueError('Current duals must be finite 21x43')
    cells=[]
    for cid,full in enumerate(frame.cells):
        ue=full.ue.clone(); glob=full.global_features.clone()
        lam=duals[cid].to(ue)
        ue[:,15]=lam[:40]/(1+lam[:40]);glob[8:11]=lam[40:]/(1+lam[40:])
        cells.append(replace(full,ue=ue,global_features=glob))
    return replace(frame,cells=tuple(cells))


class JointAllocationQ(nn.Module):
    """Scalar nonlinear complete-allocation Q; twins instantiate independently."""
    def __init__(self):
        super().__init__()
        self.representation=NetworkRepresentation(conditioned=True)
        self.lambda_time=nn.Sequential(nn.Linear(2,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.class_time=nn.Linear(4,32)
        self.summary=nn.Linear(6,24)
        self.head=nn.Sequential(nn.Linear(120,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self,frame,allocation,duals):
        frame=relabel_frame(frame,duals)
        if allocation.shape!=(21,18,40) or allocation.dtype!=torch.bool:
            raise ValueError('Complete joint incidence required')
        prefix=ConstructionPrefix.empty(allocation.device)
        prefix=replace(prefix,incidence=allocation)
        _,context,global_token=self.representation(frame,prefix)
        multiplier=[];summary=[]
        for cid,full in enumerate(frame.cells):
            lam=duals[cid].to(context); time=full.global_features[6]
            features=torch.stack((lam[:40]/(1+lam[:40]),time.expand(40)),-1)
            valid=full.ue_valid
            embedding=(self.lambda_time(features)*valid[:,None]).sum(0)/valid.sum().clamp_min(1)
            embedding=embedding+self.class_time(torch.cat((lam[40:]/(1+lam[40:]),time[None])))
            multiplier.append(embedding)
            inc=allocation[cid].to(context.dtype)
            rank=torch.where(full.ue[:,12] >= .5,1.,(full.ue[:,10]*2).round().clamp(1,2))
            summary.append(torch.stack((full.eligible.float().mean(),full.rbg[:,2].mean(),
                inc.sum(1).mean()/8,(inc*rank[None]).sum()/(18*16),
                inc.any(1).float().mean(),inc.sum(0).mean()/18)))
        return self.head(torch.cat((context.mean(0)+global_token,
            torch.stack(multiplier).mean(0), self.summary(torch.stack(summary)).mean(0)))).squeeze(-1)


def initialize_phase4(module):
    """Common orthogonal affine initialization; no dropout or weight decay."""
    for layer in module.modules():
        if isinstance(layer,nn.Linear):
            nn.init.orthogonal_(layer.weight,gain=.01 if layer.out_features in (1,3) else math.sqrt(2))
            if layer.bias is not None: nn.init.zeros_(layer.bias)
        elif isinstance(layer,nn.LayerNorm):
            nn.init.ones_(layer.weight);nn.init.zeros_(layer.bias)
