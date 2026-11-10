#!/usr/bin/env python3
"""CUDA-only mathematical gradient acceptance. NOT a physical reward training run.

Tests all five actor native sampled-action replay and one synthetic score-step;
plus S complete-network Q gradient. In real training, the simulated score MUST
be replaced by independently recorded ledger/GAE/critic returns.
"""
from __future__ import annotations
import argparse
from dataclasses import fields, replace
import json
from pathlib import Path
import torch
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor,XPublicAux
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype
from oran_scheduler.rl.portfolio.s_mpo import JointNetworkQ
from oran_scheduler.rl.portfolio.replay import replay_native_trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError('Refusing to overwrite previous acceptance result')
    if a.device!='cuda:0' or not torch.cuda.is_available():
        raise RuntimeError('Use allocated CHPC GPU cuda:0')
    # Uses exact repository regression fixture, not invented made-up radio state.
    try:
        from test_phase6_r_actor import fullpool
    except ImportError as e:
        raise RuntimeError('Add $PWD/tests/rl to PYTHONPATH for acceptance fixture') from e
    torch.manual_seed(20490025)
    device=torch.device('cuda:0')
    torch.set_num_threads(4)
    full=fullpool(available=3,valid=(0,2,5),eligible=(0,2,5))
    full=replace(full,**{f.name:getattr(full,f.name).to(device)
        for f in fields(full) if isinstance(getattr(full,f.name),torch.Tensor)})
    obs=from_phase4(full,(0,2,5))
    raw=torch.zeros(10,4,device=device);raw[obs.ue_valid&obs.eligible,0]=64.
    nominal=torch.zeros(10,18,device=device);nominal[obs.ue_valid&obs.eligible,:3]=40.
    aux=XPublicAux(raw,nominal,'published:acceptance-fixture')
    rows={}
    for name,make in [('S',SConditionalActor),('W',WWholeGroupActor),
                      ('X',XCompletionBundleActor),('P',PCausalStudent),
                      ('T',TTwoLevelPrototype)]:
        actor=make().to(device).train()
        state=full if name=='T' else obs
        optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4)
        with torch.no_grad():
            reference=actor(state,aux,greedy=False) if name=='X' else actor(state,greedy=False)
        replay=replay_native_trace(name,actor,state,reference,x_aux=aux if name=='X' else None)
        assert torch.allclose(replay.logp,reference.logp,atol=1e-5),name
        frozen=[p.detach().clone() for p in actor.parameters()]
        optimizer.zero_grad(set_to_none=True)
        # -logp is a diagnostic gradient ONLY; no false packet reward inferred.
        loss=-replay.logp
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(actor.parameters(),.5)
        assert torch.isfinite(gn),name
        optimizer.step()
        changed=sum(not torch.equal(old,p) for old,p in zip(frozen,actor.parameters()))
        assert changed>0,name
        rows[name]={'optimizer_updates':1,'changed_parameter_tensors':changed,
                    'gradient_norm':float(gn.detach()),'old_logp':float(reference.logp.detach()),
                    'replay_logp':float(replay.logp.detach())}
        print('PORTFOLIO_LEARNER_GRADIENT_ACCEPTANCE',name,json.dumps(rows[name]),flush=True)
        del actor, optimizer
        torch.cuda.empty_cache()
    q=JointNetworkQ().to(device)
    allocation=torch.zeros((21,18,40),device=device,dtype=torch.bool)
    allocation[0,0,0]=True
    pred=q([full]*21,allocation)
    assert pred.ndim==0 and torch.isfinite(pred)
    pred.square().backward()
    q_grad=sum(float(p.grad.abs().sum()) for p in q.parameters() if p.grad is not None)
    assert q_grad>0
    result={'schema':'portfolio-learning-acceptance-v0.4','device':torch.cuda.get_device_name(0),
            'diagnostic_only':True,'real_phy_training_updates':0,'actor_gradients':rows,
            'S_joint_network_Q_gradient_sum':q_grad}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print('PORTFOLIO_FIVE_LEARNER_GRADIENT_ACCEPTANCE_COMPLETE',json.dumps({'out':str(a.out)}),flush=True)

if __name__=='__main__':main()
