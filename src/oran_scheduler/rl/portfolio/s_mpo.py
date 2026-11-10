"""S: sampled MPO E/M-step numerical core, full-network action Q prototype.

No Bellman replay or physical rollout is implied by these pure math functions.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .common import weighted_loglikelihood


def sampled_mpo_weights(q:torch.Tensor,eta:torch.Tensor|float):
    """q [B,N] detached complete-network Q estimates from frozen reference."""
    if q.ndim!=2 or q.shape[1]<2:
        raise ValueError('MPO expects [world batch, >=2 samples]')
    if bool((torch.as_tensor(eta,device=q.device)<=0).any()):
        raise ValueError('eta must be positive')
    return torch.softmax((q.detach()-q.detach().amax(-1,keepdim=True))/eta,dim=-1)


def mpo_eta_loss(q:torch.Tensor,eta:torch.Tensor,kl_budget=.1):
    """L_eta = eta*(eps + mean(logmeanexp(Q/eta))) with stabilization."""
    if q.ndim!=2 or eta.numel()!=1 or bool(eta.detach()<=0):
        raise ValueError('Invalid E-step inputs')
    centered=q.detach()-q.detach().amax(-1,keepdim=True)
    normalized=torch.logsumexp(centered/eta,dim=-1)-torch.log(q.new_tensor(q.shape[-1]))
    return eta*kl_budget+eta*normalized.mean() + q.detach().amax(-1).mean()


def mpo_projection_loss(trace_logps,weights,kl_reference_new,alpha:torch.Tensor):
    """E-step weights frozen. KL measured on INDEPENDENT reference traces."""
    if trace_logps.shape!=weights.shape or trace_logps.ndim!=2:
        raise ValueError('Need [B,N] exact trace logprobs')
    if alpha.numel()!=1 or bool(alpha.detach()<0): raise ValueError('KL penalty must be nonnegative')
    norm=weights.detach()/weights.detach().sum(-1,keepdim=True).clamp_min(1e-12)
    return -(norm*trace_logps).sum(-1).mean()+alpha*kl_reference_new


class JointNetworkQ(nn.Module):
    """Non-additive complete-world Q, first validation prototype.

    Input: 21 causal Phase4CausalTensors, binary [21,18,40] membership and
    optional per-cell fixed dual weights [21,43]. Uses no hidden radio truth.
    This is NOT the final full E64-59 twin-critic architecture in Phase IV.
    """
    def __init__(self):
        super().__init__()
        self.ue=nn.Linear(16,64)
        self.rbg=nn.Linear(6,64)
        self.glob=nn.Linear(12,64)
        self.membership=nn.Linear(3,64)
        block=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,
                                          dropout=0,batch_first=True,norm_first=True)
        self.attn=nn.TransformerEncoder(block,num_layers=2,enable_nested_tensor=False)
        self.readout=nn.Sequential(nn.Linear(64+3,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self,causal_cells,allocation,dual=None):
        if len(causal_cells)!=21 or allocation.shape!=(21,18,40) or allocation.dtype!=torch.bool:
            raise ValueError('Complete Q requires all 21 cells and [21,18,40] Boolean allocation')
        if dual is None:
            dual=allocation.new_zeros((21,43),dtype=torch.float)
        if dual.shape!=(21,43): raise ValueError('Dual input must have 21x43 entries')
        results=[]
        for c,obs in enumerate(causal_cells):
            obs.require_radio()
            if obs.ue.shape!=(40,16):raise ValueError('Incomplete causal UE pool')
            inc=allocation[c].float()
            served=inc.sum(0)/18
            group=inc.sum(-1)/8
            context=self.ue(obs.ue)+(served[:,None]*self.membership.weight[:,0][None,:])
            bands=self.rbg(obs.rbg)+(group[:,None]*self.membership.weight[:,1][None,:])
            global_token=self.glob(obs.global_features)[None]
            tokens=torch.cat((context,bands,global_token),dim=0)
            valid=torch.cat((obs.ue_valid,torch.ones(19,dtype=torch.bool,device=tokens.device)))
            pooled=self.attn(tokens[None],src_key_padding_mask=(~valid)[None])[0]
            local=(pooled*valid[:,None]).sum(0)/valid.sum().clamp_min(1)
            results.append(local)
        cells=torch.stack(results)
        # Whole-network nonlinearity across interacting cells; non-additive in actions.
        center=cells.mean(0)+cells.amax(0)
        lambda_stats=torch.stack((dual.mean(),dual.abs().mean(),dual.amax())).to(center.dtype)
        return self.readout(torch.cat((center,lambda_stats))) .squeeze(-1)
