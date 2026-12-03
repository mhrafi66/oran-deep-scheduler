"""A legal STOP-only minibatch cannot turn teacher Adam momentum into MPO learning."""
from dataclasses import replace

import torch
from test_w_value_critic import public_world
from oran_scheduler.rl.portfolio.network_models import capture_public_frame
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.s_training import SampledMPOTrainer, WorldReplayEntry
from oran_scheduler.utils.repro_trace import digest


def test_stop_only_batch_preserves_actor_moments_and_positive_control_trains():
    torch.manual_seed(317)
    actor = SConditionalActor()
    trainer = SampledMPOTrainer(actor,candidates=3)
    # Seed real nonzero Adam moments exactly as a preceding optimizer update does.
    trainer.actor_optimizer.zero_grad(set_to_none=True)
    sum(p.square().sum() for p in actor.parameters()).backward()
    trainer.actor_optimizer.step()
    entry = WorldReplayEntry(capture_public_frame(public_world(1)),None,{0:()}, {},
        torch.zeros(21,18,40,dtype=torch.bool),torch.ones(21,44),True,0)
    prices=torch.full((21,43),.1,dtype=torch.float64)
    snapshot=lambda: digest((actor.state_dict(),trainer.actor_optimizer.state_dict(),
                              trainer.raw_eta,trainer.eta_optimizer.state_dict(),trainer.alpha))
    before=snapshot()
    result=trainer.update([entry],prices)
    assert result['genuine_policy_atoms']==0 and result['actor_skipped']
    assert result['q_parameter_tensors_changed']>0 and snapshot()==before
    result=trainer.update([replace(entry,shortlists={0:(0,2,5)})],prices)
    assert result['genuine_policy_atoms']>0
    assert any(row['accepted'] and row['gradient_norm']>0 and row['policy_loss']>0
               and row['changed_parameter_tensors']>0 for row in result['actor'])
