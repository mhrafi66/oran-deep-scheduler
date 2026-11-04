"""Local V64 critic-only microbenchmark. Synthetic causal observations; no Sionna."""
import argparse
import json
import time
import torch
from oran_scheduler.rl.phase6_r_critic import RFullPoolV64
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors
from oran_scheduler.rl.phase6_r_critic import RPrefixValueInput


def fixture():
    # Self-contained, synthetic causal fixture; no Sionna / hidden channel.
    ue=torch.zeros(40,16)
    ue[:,10]=.5
    packet=torch.zeros(40,4,14)
    packet_valid=torch.zeros(40,4,dtype=torch.bool)
    history=torch.zeros(40,8,6)
    history_valid=torch.zeros(40,8,dtype=torch.bool)
    edge=torch.zeros(40,18,8)
    edge_valid=torch.zeros(40,18,dtype=torch.bool)
    pair=torch.zeros(18,40,40,4)
    rbg=torch.zeros(18,6)
    rbg[:,2]=1
    ue_valid=torch.ones(40,dtype=torch.bool)
    eligible=torch.ones(40,dtype=torch.bool)
    ue[:,0]=torch.linspace(.1,.9,40)
    packet_valid[:,0]=True
    history_valid[:,0]=True
    edge_valid[:]=True
    edge[:,:,5]=1
    data=Phase4CausalTensors(tti_index=3,ue=ue,packet=packet,packet_valid=packet_valid,
        history=history,history_valid=history_valid,edge=edge,edge_valid=edge_valid,
        pair=pair,rbg=rbg,global_features=torch.zeros(12),prefix=torch.zeros(18,10,5),
        ue_valid=ue_valid,eligible=eligible,radio_complete=True,report_tti=2,
        radio_source_id='published:synthetic-critic-only-benchmark')
    inc=torch.zeros(18,40,dtype=torch.bool)
    inc[0,0]=True
    return RPrefixValueInput(data,inc,torch.zeros(18,dtype=torch.bool),1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--iterations',type=int,default=5)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--memory-ceiling-gib',type=float,default=36.)
    args=parser.parse_args()
    if args.iterations<1 or args.warmup<0:
        parser.error('Invalid iteration or warmup count')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU not available')
    torch.manual_seed(204)
    example_obs=fixture().to(device)
    net=RFullPoolV64().to(device).train()
    opt=torch.optim.Adam(net.parameters(),lr=2e-4)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    durations=[]
    for idx in range(args.warmup+args.iterations):
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        v=net(example_obs)
        targets=v.detach()+torch.linspace(-.1,.1,44,device=device)
        loss=RFullPoolV64.masked_mse(v,targets,net.value_mask(example_obs))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if device.type=='cuda':torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start
        if idx>=args.warmup:durations.append(elapsed)
    stats={'device':str(device),'parameters':sum(p.numel() for p in net.parameters()),
           'iterations':len(durations),'mean_step_seconds':sum(durations)/len(durations),
           'max_step_seconds':max(durations),'test_loss':float(loss.detach())}
    if device.type=='cuda':
        stats.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    print('R_CRITIC_SLICE2_METRICS',json.dumps(stats,sort_keys=True),flush=True)
    if device.type=='cuda' and stats['peak_reserved_bytes'] > args.memory_ceiling_gib*1024**3:
        raise RuntimeError('Critic-only memory exceeds ceiling')
    assert all(torch.isfinite(p).all() for p in net.parameters())
    print('PHASE6_R_CRITIC_44_VALUE_AND_BACKPROP_PASS',flush=True)
    print('PHASE6_R_CRITIC_LOCAL_SMOKE_PASS',flush=True)

if __name__=='__main__':main()
