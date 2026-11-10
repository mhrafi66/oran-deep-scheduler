"""CPU-only v1.1 matched-evaluation accounting and exact checkpoint checks."""
import pytest
import torch

from run_phase4_w_v11_matched_eval import aggregate,validate_checkpoint
from check_phase4_w_v11_resume_equivalence import checkpoint_mismatches


def toy_row(i, W_initial, W_trained, PF):
    policies={}
    for name,n in zip(('W_initial','W_trained','SU_PF_reported'),
                      (W_initial,W_trained,PF)):
        policies[name] = dict(timely_bytes=n,offered_bytes=100,
            packet_completion_jain=n/100,scheduled_user_rbg_assignments=1,
            cost_sum=0.25)
    return dict(index=i,seed=i,policies=policies)


def test_same_seed_paired_aggregation_not_cross_seed():
    output=aggregate([toy_row(0,10,30,20),toy_row(1,90,50,60)])
    assert output['totals']['W_trained']['timely_bytes']==80
    assert output['paired']['trained_minus_W_initial']['paired_byte_differences']==[20,-40]
    assert output['paired']['trained_minus_SU_PF_reported']['mean_delta_bytes']==0
    assert output['paired']['trained_minus_W_initial']['negative']==1


def test_reject_incompatible_checkpoint_or_prices():
    ck=dict(schema='W-v10-constrained-bounded-cohorts',source_sha256='hash',
            config=dict(seed=12,active_cells=3,packet_bytes=64),next_episode=5,
            modules={'actor':{'weight':torch.ones(2)}},
            service_dual_controller={'version':1,'values':torch.ones(21,43)*.1})
    assert validate_checkpoint(ck,'hash')['seed']==12
    with pytest.raises(ValueError,match='source'):
        validate_checkpoint(ck,'other')
    with pytest.raises(ValueError,match='prices'):
        validate_checkpoint({**ck,'service_dual_controller':{'values':torch.ones(20,43)}},'hash')


def test_resume_check_finds_optimizer_and_rng_drift():
    x=dict(schema='W-v10-constrained-bounded-cohorts',
           modules=dict(actor={'a':torch.ones(2)}),
           optimizers=dict(actor={'state':{0:{'step':torch.tensor(3)}}}),
           cuda_rng_state=torch.tensor([1,2],dtype=torch.uint8),
           next_episode=5)
    assert checkpoint_mismatches(x,x)==[]
    y=dict(x,optimizers=dict(actor={'state':{0:{'step':torch.tensor(4)}}}),
           cuda_rng_state=torch.tensor([1,3],dtype=torch.uint8))
    errs=checkpoint_mismatches(x,y)
    assert len(errs)==2
    assert any('optimizers' in e for e in errs)
    assert any('cuda_rng' in e for e in errs)
