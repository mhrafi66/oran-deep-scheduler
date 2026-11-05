"""Synthetic 21-cell V64 benchmark; NOT a Sionna or PPO training test."""
import argparse
import json
import statistics
import time

import torch

from oran_scheduler.rl.phase6_r_network_critic import RNetworkV64
from tests.rl.test_phase6_r_network_critic import fixture


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--iterations',type=int,default=3)
    parser.add_argument('--memory-ceiling-gib',type=float,default=36.)
    a=parser.parse_args()
    if a.warmup<0 or a.iterations<1:
        parser.error('Need warmup >=0, iterations>=1')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Allocated GPU is required for CUDA smoke')
    torch.set_num_threads(4)
    torch.manual_seed(1284)
    inp=fixture(stage=1).to(device)
    critic=RNetworkV64().to(device).train()
    optimizer=torch.optim.Adam(critic.parameters(),lr=2e-4)
    def step():
        optimizer.zero_grad(set_to_none=True)
        pred=critic(inp)
        tgt=pred.detach()+torch.linspace(-.025,.025,44,device=device)[None,:]
        loss=critic.masked_mse(pred,tgt.expand_as(pred),critic.value_mask(inp))
        loss.backward()
        optimizer.step()
        if not bool(torch.isfinite(loss)):
            raise AssertionError('Non-finite critic loss')
        return float(loss.detach())
    for _ in range(a.warmup):
        step()
    if device.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    times=[]
    losses=[]
    for _ in range(a.iterations):
        start=time.perf_counter()
        losses.append(step())
        if device.type=='cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
    allocated=reserved=None
    if device.type=='cuda':
        allocated=torch.cuda.max_memory_allocated(device)
        reserved=torch.cuda.max_memory_reserved(device)
        if reserved > a.memory_ceiling_gib * 2**30:
            raise RuntimeError('Network critic exceeds memory ceiling')
    result={'device':str(device),'cells':21,'full_pool_ues_per_cell':40,
       'value_outputs_per_cell':44,'parameters':sum(p.numel() for p in critic.parameters()),
       'warmup':a.warmup,'iterations':a.iterations,'mean_step_seconds':statistics.mean(times),
       'max_step_seconds':max(times),'last_loss':losses[-1],
       'peak_allocated_bytes':allocated,'peak_reserved_bytes':reserved}
    print('R_NETWORK_CRITIC_SLICE3_METRICS',json.dumps(result,sort_keys=True),flush=True)
    print('PHASE6_R_21CELL_44_VALUE_BACKPROP_PASS',flush=True)
    print('PHASE6_R_NETWORK_CRITIC_ONLY_SMOKE_PASS',flush=True)


if __name__=='__main__':
    main()
