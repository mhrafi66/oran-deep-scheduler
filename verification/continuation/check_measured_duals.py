"""Exercise the C6 update itself on four fresh real CPU cohorts, without fast-forwarding training."""
from pathlib import Path
import json
import torch
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
from oran_scheduler.rl.portfolio.native_runtime import NativeRuntime
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.utils.physical_rng import bootstrap
from oran_scheduler.utils.repro_trace import digest


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bootstrap(814,'W')
    c=json.loads(Path('configs/temporal/W.json').read_text())
    c['temporal'].update(users=2,injection=2,deadline=2,ack_delay=1,report_age=1)
    learner=IndependentLearner('W',WWholeGroupActor(),c)
    rt=NativeRuntime(learner,source_fingerprint('.'),window=2,labels=2)
    before=digest(learner.actor.state_dict())
    update=rt.advance_duals()
    assert len(rt.duals.used_evaluation_ids)==4 and rt.duals.snapshot().shape==(21,43)
    assert rt.duals.version==1 and rt.next_dual==16384 and before==digest(learner.actor.state_dict())
    print(json.dumps(dict(source=source_fingerprint('.'),training_world_ttis=learner.world_ttis,
        qualification='Four fresh physical cohorts; evaluation callback only.',update=update,
        evaluation_ids=sorted(rt.duals.used_evaluation_ids)),indent=2))


if __name__=='__main__':main()
