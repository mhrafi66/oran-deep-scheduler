import json
from pathlib import Path
import pytest
import torch
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.network_models import ConstructionPrefix, capture_public_frame
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from test_w_value_critic import public_world
from scientific_phase4_sx import PILOT, FRESH, assess


def test_live_x_cold_prior_and_physical_units():
    cfg=json.loads(Path('configs/temporal/X.json').read_text())
    learner=IndependentLearner('X',XCompletionBundleActor(),cfg)
    critic=learner.critic
    frame=capture_public_frame(public_world(0,second_ue=True))
    prefix=ConstructionPrefix.empty()
    with torch.no_grad():
        assert torch.count_nonzero(critic(frame,prefix))==0
        critic.reward[-1].bias.fill_(1)
    value=critic(frame,prefix)
    assert torch.equal(value[:,0],torch.full((21,),1/1024.))
    assert torch.count_nonzero(value[:,1:])==0
    (1024*value[:,0].mean()).backward()
    assert critic.reward[-1].bias.grad.item()==pytest.approx(1.0)


@pytest.mark.parametrize('fault',[None,'zero','incomplete','seed','denominator','stale','counts'])
def test_scientific_gate_fails_closed(tmp_path,fault):
    runtime={'cuda':'12','devices':['test'],'deterministic':True}
    for seed in PILOT+FRESH:
        folder=tmp_path/'paired'/str(seed)
        for arm,sha in [('candidate','new'),('baseline','old')]:
            sub=folder/arm/'X';sub.mkdir(parents=True)
            binding=dict(source='s',training_source='s',checkpoint=sha,seed=seed,device='cuda:0',
                         runtime=runtime,runtime_matches=True)
            if fault=='stale' and arm=='candidate':binding['training_source']='unknown'
            (sub/'X-binding.json').write_text(json.dumps(binding))
        rows=[]
        for arm,sha in [('candidate','new'),('baseline','old')]:
            for w in ('initial','trained'):
                for m in ('sampled','greedy'):
                    q=2 if arm=='candidate' else 1
                    bad=fault=='zero' and arm=='candidate' and w=='trained' and m=='greedy'
                    total=10+int(fault=='denominator' and arm=='candidate')
                    rows.append(dict(arm=arm,arch='X',checkpoint=sha,weights=w,mode=m,physical_ttis=16,
                        seed=seed+int(fault=='seed'),offered_bytes=total,timely_bytes=0 if bad else q,
                        failed_bytes=total-(0 if bad else q)+int(fault=='counts'),scheduled_user_rbg_assignments=0 if bad else q))
        if fault=='incomplete':rows.pop()
        (folder/'matched.json').write_text(json.dumps(rows))
    result=assess(tmp_path,'X','s','new',runtime,'cuda:0','old')
    assert result['passed']==(fault is None)
    if fault=='zero':
        assert (result['complete_seeds'],result['failed_seeds'])==(6,6)
        assert all('zero trained greedy assignments' in row['errors'] for row in result['scenarios'])
