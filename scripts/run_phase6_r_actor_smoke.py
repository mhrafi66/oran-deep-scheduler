#!/usr/bin/env python3
"""Architecture R actor-only smoke/benchmark. Synthetic *causal* fixture.

Not a PHY benchmark or a learning run. No Sionna/channel/packet-world is executed.
"""
from __future__ import annotations
import argparse
import json
import statistics
import time

import torch

from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.simulator.phase4_observation import Phase4CausalTensors


def fixture(n: int = 10) -> Phase4CausalTensors:
    if not 1 <= n <= 10:
        raise ValueError('n must be 1..10')
    u=torch.zeros(40,16)
    p=torch.zeros(40,4,14)
    pv=torch.zeros(40,4,dtype=torch.bool)
    h=torch.zeros(40,8,6)
    hv=torch.zeros(40,8,dtype=torch.bool)
    e=torch.zeros(40,18,8)
    ev=torch.zeros(40,18,dtype=torch.bool)
    pair=torch.zeros(18,40,40,4)
    rbgs=torch.zeros(18,6)
    rbgs[:,2]=1.
    rbgs[:,0]=1/16
    valid=torch.zeros(40,dtype=torch.bool)
    eligible=torch.zeros(40,dtype=torch.bool)
    for i in range(n):
        valid[i]=eligible[i]=True
        u[i,0]=.15+i*.01
        u[i,10]=.5 if i%2==0 else 1.
        p[i,0,0]=.5
        p[i,0,9]=1.
        pv[i,0]=True
        h[i,0,0]=.2
        hv[i,0]=True
        e[i,:,0]=.4
        e[i,:,5]=1.
        ev[i,:]=True
    pair[:,:n,:n,2]=1.
    return Phase4CausalTensors(
        tti_index=1,ue=u,packet=p,packet_valid=pv,history=h,history_valid=hv,
        edge=e,edge_valid=ev,pair=pair,rbg=rbgs,global_features=torch.zeros(12),
        prefix=torch.zeros(18,10,5),ue_valid=valid,eligible=eligible,
        radio_complete=True,report_tti=0,radio_source_id='published:synthetic-actor-fixture',
    )


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--iters',type=int,default=8)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--users',type=int,default=10)
    parser.add_argument('--memory-ceiling-gib',type=float,default=36.)
    args=parser.parse_args()
    if args.iters < 2 or args.warmup < 0 or args.memory_ceiling_gib<=0:
        parser.error('Invalid iteration or memory budget')
    if str(args.device).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('GPU test requires an actual allocated CUDA GPU')
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    torch.manual_seed(2026)
    model=RRelationalActor().to(args.device).train()
    obs=from_phase4(fixture(args.users),tuple(range(args.users))).to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    def sync():
        if str(args.device).startswith('cuda'):
            torch.cuda.synchronize(args.device)
    measurements=[]
    for j in range(args.warmup+args.iters):
        sync()
        start=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        tr=model(obs)
        # Differentiability exercise ONLY; NOT a PPO or scientifically defined reward.
        loss=-tr.logp/18 - .001 * tr.stage_entropy.mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite actor-only smoke loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.)
        optimizer.step()
        sync()
        elapsed=time.perf_counter()-start
        if j>=args.warmup:
            measurements.append(elapsed)
    with torch.no_grad():
        tr=model(obs,greedy=True)
        replay=model.rollout(obs,actions=tr.actions)
        assert torch.allclose(tr.logp,replay.logp,atol=1e-4)
        assert tr.actions.shape==(8,18)
        assert tr.legal_masks.shape==(8,18,11)
        assert (tr.actions[:,17]>=0).all()
    params=sum(p.numel() for p in model.parameters())
    result={
        'device':str(args.device),'users':args.users,'parameters':params,
        'mean_forward_backward_update_seconds':statistics.mean(measurements),
        'p95_sample_seconds':sorted(measurements)[max(0,int(.95*len(measurements))-1)],
        'max_sample_seconds':max(measurements),'iterations_measured':len(measurements),
    }
    if str(args.device).startswith('cuda'):
        result['peak_allocated_bytes']=torch.cuda.max_memory_allocated(args.device)
        result['peak_reserved_bytes']=torch.cuda.max_memory_reserved(args.device)
        assert result['peak_reserved_bytes'] < args.memory_ceiling_gib*(2**30), 'Actor memory ceiling exceeded'
    print('R_ACTOR_SMOKE_METRICS',json.dumps(result,sort_keys=True))
    print('PHASE6_R_ACTOR_E64_D64_TRACE_PASS')
    print('PHASE6_R_ACTOR_BACKPROP_MEMORY_PASS')
    print('PHASE6_R_ACTOR_ONLY_SMOKE_PASS')

if __name__=='__main__':
    main()
