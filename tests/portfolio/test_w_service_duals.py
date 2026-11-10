"""W v1.0: 21x43 constrained updates from four fresh closed cohorts."""
import pytest
import torch

from oran_scheduler.rl.portfolio.physical_returns import CompletedCohortTargets
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.simulator.phase4_objective import Phase4DualController


def cohort(duals, version, *, ue_violation=.4, class_violation=-.2):
    fb = torch.zeros(3,21,44,dtype=torch.float64)
    fb[0,:,1] = ue_violation
    fb[1,:,41] = class_violation
    fb[2,:,0] = .01
    return CompletedCohortTargets(
        feedback=fb,component_returns=fb.clone(),
        world_lagrangian=torch.zeros(3,dtype=torch.float64),
        world_returns=torch.zeros(3,dtype=torch.float64),
        actor_presence=torch.zeros(3,21,dtype=torch.bool),
        duals=duals.clone(),dual_version=version)


def test_physical_duals_frozen_four_independent_completed_evaluations():
    ctl=WServiceDualController(initial=.1,lr=.01)
    snap=ctl.snapshot()
    first=[cohort(snap,ctl.version) for _ in range(4)]
    with pytest.raises(ValueError,match='four fresh'):
        ctl.update_from_completed_evaluations(first[:3],['a','b','c'])
    assert ctl.version==0 and torch.equal(ctl.snapshot(),snap)
    with pytest.raises(ValueError,match='fresh'):
        ctl.update_from_completed_evaluations(first,['a','b','c','c'])
    result=ctl.update_from_completed_evaluations(first,['a','b','c','d'])
    assert result.old_version==0 and result.new_version==1
    assert ctl.version==1
    assert torch.allclose(ctl.values[:,0],torch.full((21,),.104,dtype=torch.float64))
    assert torch.allclose(ctl.values[:,40],torch.full((21,),.098,dtype=torch.float64))
    assert torch.allclose(ctl.values[:,1],torch.full((21,),.1,dtype=torch.float64))
    assert result.changed_components==42
    with pytest.raises(ValueError,match='fresh'):
        ctl.update_from_completed_evaluations(first,['a','b','c','d'])
    with pytest.raises(ValueError,match='version'):
        ctl.update_from_completed_evaluations(first,['e','f','g','h'])


def test_price_checkpoint_restores_version_and_ids():
    c=WServiceDualController()
    c.update_from_completed_evaluations(
        [cohort(c.snapshot(),0) for _ in range(4)], ['s1','s2','s3','s4'])
    recovered=WServiceDualController()
    recovered.load_state_dict(c.state_dict())
    assert recovered.version==1
    assert torch.equal(recovered.snapshot(),c.snapshot())
    assert recovered.used_evaluation_ids=={'s1','s2','s3','s4'}
    with pytest.raises(ValueError):
        recovered.load_state_dict({**c.state_dict(),'version':-1})
    with pytest.raises(ValueError):
        recovered.load_state_dict({**c.state_dict(),'values':torch.full((21,43),21.)})


def test_finite_clipped_price_updates():
    c=WServiceDualController(initial=.1,lr=1.,maximum=20.)
    cohorts=[cohort(c.snapshot(),0,ue_violation=100.,class_violation=-100.) for _ in range(4)]
    c.update_from_completed_evaluations(cohorts,list('abcd'))
    assert float(c.values[:,0].max())==20.
    assert float(c.values[:,40].max())==0.
    with pytest.raises(ValueError):
        WServiceDualController(initial=float('nan'))


def test_simulator_public_price_initialization_one_shot_and_validation():
    one=Phase4DualController(num_cells=1,num_ues=40,initial=0.)
    row=tuple([.1]*40+[.2,.3,.4])
    one.initialize_frozen([row],version=2)
    assert one.version==2
    assert one.snapshot()==(row,)
    with pytest.raises(RuntimeError,match='once'):
        one.initialize_frozen([row],version=3)
    for bad in ([tuple([.1]*42)], [tuple([.1]*42+[float('nan')])],
                [tuple([.1]*42+[21.])]):
        with pytest.raises(ValueError):
            Phase4DualController(num_cells=1,num_ues=40).initialize_frozen(bad)
    with pytest.raises(ValueError):
        Phase4DualController(num_cells=1,num_ues=40).initialize_frozen([row],version=-1)
