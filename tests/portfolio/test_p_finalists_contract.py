"""Exact P.6 seeded finalist selection: do not collapse duplicate allocations."""
from types import SimpleNamespace
import torch
import pytest
from oran_scheduler.rl.portfolio.p_training import select_p_finalist_indices, plan_label
from oran_scheduler.rl.portfolio.p_planning import CausalBelief


def _scores(values):
    return torch.tensor(values, dtype=torch.float64).unsqueeze(-1).expand(32, 8).clone()


def test_p6_search_top_eight_and_preserve_baseline_without_deduplication():
    values = [float(i) for i in range(32)]
    ids = select_p_finalist_indices(_scores(values))
    assert ids == (0, 31, 30, 29, 28, 27, 26, 25)
    assert len(ids) == len(set(ids)) == 8


def test_p6_retains_baseline_if_already_top_eight_and_ties_are_stable():
    values = [0.] * 32
    values[0] = 100.
    assert select_p_finalist_indices(_scores(values)) == tuple(range(8))
    assert select_p_finalist_indices(_scores([0.] * 32)) == tuple(range(8))


def test_p6_rejects_bad_shapes_or_nan():
    for x in (torch.zeros(31,8), torch.zeros(32,7),
              torch.full((32,8), float('nan'))):
        with pytest.raises(ValueError):
            select_p_finalist_indices(x)


def test_p6_label_keeps_eight_even_when_all_32_allocations_duplicate():
    class Backend:
        def posterior(self, tape, *, particles, seed):
            assert particles == 128
            return CausalBelief(0,0,torch.arange(128).reshape(128,1),
                                torch.zeros(128), 'causal_prior:test')
        def proposals(self, tape, student, *, focal_cell, count, seed):
            assert count == 32
            tape.duplicates = (0,)*32
            return tuple(range(32))
        def evaluate(self, tape, belief, candidate, *, student, frozen_value,
                     duals, horizon, scenario_seed):
            assert horizon == 16
            return float(candidate)

    student = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    tail = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    tape=SimpleNamespace(duplicates=())
    label=plan_label(backend=Backend(),public_history=tape,student=student,
                     frozen_value=tail,duals=torch.zeros(21,43),focal_cell=0,
                     root_seed=5001,live_seed=9001,iteration=0,dual_version=0,
                     student_version=0)
    assert label.candidates == (0,31,30,29,28,27,26,25)
    assert tuple(tape.duplicates) == (0,)*32
    assert label.validation_scores.shape == (8,8)
    assert label.baseline_score == 0.
    assert set(label.search_seeds).isdisjoint(label.validation_seeds)
    assert 9001 not in label.search_seeds + label.validation_seeds


def test_identical_canonical_plans_share_physical_scenario_scores_without_dropping_labels():
    class Backend:
        calls=0
        def posterior(self,tape,*,particles,seed):
            return CausalBelief(0,0,torch.arange(128).reshape(128,1),torch.zeros(128),
                                'causal_prior:test')
        def proposals(self,tape,student,*,focal_cell,count,seed):
            tape.duplicates=(0,)*32
            actions=torch.zeros(8,2,9,dtype=torch.long)
            return tuple(SimpleNamespace(actions=actions.clone(), origin='repeat', index=i) for i in range(32))
        def evaluate(self,tape,belief,candidate,*,student,frozen_value,
                     duals,horizon,scenario_seed):
            self.calls += 1
            return 3.5

    backend=Backend()
    student=torch.nn.Linear(1,1).eval().requires_grad_(False)
    tail=torch.nn.Linear(1,1).eval().requires_grad_(False)
    label=plan_label(backend=backend,public_history=SimpleNamespace(duplicates=()),
                     student=student,frozen_value=tail,duals=torch.zeros(21,43),
                     focal_cell=0,root_seed=100,live_seed=999,iteration=0,
                     dual_version=0,student_version=0)
    assert len(label.candidates)==8
    assert label.unique_search_roots==1
    assert label.unique_validation_roots==1
    assert backend.calls == 16  # 8 independent search + 8 validation scenarios
    assert torch.all(label.validation_scores==3.5)
