"""Causal Expert Iteration orchestration; calibrated radio backend is REQUIRED.

There is deliberately no adapter that clones a live world's private H/RNG.
The backend must construct particles from a public history and independent
streams, advance the common physical ledger for 16 TTIs, and bootstrap from
the frozen observation value after that horizon. The physical implementation lives in p_scenario. The runner requires a
passing, source-bound held-out forecast file before fitting labels.
"""
from dataclasses import dataclass
from typing import Protocol
import torch
from .p_planning import CausalBelief,assert_independent_scenario_seeds
from .s_training import world_reference_kl
from oran_scheduler.utils.event_rng import event_seed


class CausalScenarioBackend(Protocol):
    def posterior(self, public_history, *, particles: int, seed: int) -> CausalBelief: ...
    def proposals(self, public_history, student, *, focal_cell: int, count: int, seed: int) -> tuple: ...
    def evaluate(self, public_history, belief, candidate, *, student, frozen_value,
                 duals, horizon: int, scenario_seed: int) -> float: ...


@dataclass(frozen=True)
class PlanLabel:
    public_history: object
    focal_cell: int
    candidates: tuple
    validation_scores: torch.Tensor
    baseline_score: float
    search_seeds: tuple
    validation_seeds: tuple
    iteration: int
    dual_version: int
    student_version: int
    # Number of physically distinct candidate root plans actually evaluated.
    # Duplicates remain explicit distillation atoms but share physical scores.
    unique_search_roots: int = 32
    unique_validation_roots: int = 8


def select_p_finalist_indices(search_scores: torch.Tensor) -> tuple[int, ...]:
    """Frozen P.6: search top eight, retain baseline, preserve duplicates.

    Candidate *indices* are independent teacher proposals even if allocations
    coincide. P.6 explicitly records duplicates but does not deduplicate the
    search pool. The baseline must occupy finalist position zero because P2's
    baseline-relative objective and downstream diagnostics require that order.
    """
    if search_scores.shape != (32, 8) or not torch.isfinite(search_scores).all():
        raise ValueError('P requires finite 32-by-8 independent search scores')
    means = search_scores.detach().double().mean(dim=1).cpu().tolist()
    # Stable tie-breaking never relies on dictionary or CUDA iteration order.
    ranked = sorted(range(32), key=lambda i: (-means[i], i))[:8]
    if 0 not in ranked:
        ranked[-1] = 0  # baseline replaces the lowest of the top eight
    chosen = (0, *(i for i in ranked if i != 0))
    if len(chosen) != 8 or len(set(chosen)) != 8:
        raise AssertionError('P finalist index-selection contract was violated')
    return chosen


def _physical_action_key(candidate):
    """Canonical physical allocation; origin/index never affect the PHY.

    Return None for injected backends without a native action tensor so that
    caching never conflates opaque candidate objects. For P's actual backend,
    actions are the full canonical [8,2,9] S-construction trace.
    """
    actions=getattr(candidate, 'actions', None)
    if actions is None:
        return None
    if not isinstance(actions, torch.Tensor) or actions.shape!=(8,2,9) or actions.dtype!=torch.long:
        raise ValueError('P physical score cache requires canonical full S action traces')
    return actions.detach().cpu().contiguous().numpy().tobytes()


def plan_label(*,backend,public_history,student,frozen_value,duals,focal_cell,
               root_seed,live_seed,iteration,dual_version,student_version,posterior_seed=None):
    if backend is None:
        raise RuntimeError('P requires an audited causal posterior and physical scenario backend')
    if any(p.requires_grad for p in student.parameters()) or any(p.requires_grad for p in frozen_value.parameters()):
        raise ValueError('Planner student and tail evaluator must remain frozen')
    derive=lambda name,i:event_seed(root_seed,'planner',iteration,focal_cell,name,i)%(2**63-1)
    search=tuple(derive('search',i) for i in range(8))
    validation=tuple(derive('validation',i) for i in range(8))
    assert_independent_scenario_seeds(search,validation,live_seed)
    belief=backend.posterior(public_history,particles=128,seed=derive('posterior',0) if posterior_seed is None else posterior_seed)
    belief.validate()
    candidates=backend.proposals(public_history,student,focal_cell=focal_cell,count=32,seed=derive('proposals',0))
    if len(candidates)!=32:raise ValueError('P requires exactly 32 root proposals, baseline at index 0')
    def evaluate(candidate,seeds):
        return torch.tensor([backend.evaluate(public_history,belief,candidate,student=student,
            frozen_value=frozen_value,duals=duals,horizon=16,scenario_seed=s) for s in seeds],dtype=torch.float64)
    def scores_with_exact_duplicate_reuse(plans,seeds):
        # P.6 preserves all 32 candidate *indices* (including repeated
        # allocations). The same complete action under identical public
        # history, belief, frozen student and scenario seed has exactly the
        # same physical rollout. Avoid replaying that hypothetical past.
        unique=[]
        lookup={}
        indices=[]
        for i,candidate in enumerate(plans):
            key=_physical_action_key(candidate)
            key=('opaque',i) if key is None else key
            if key not in lookup:
                lookup[key]=len(unique)
                unique.append(candidate)
            indices.append(lookup[key])
        if hasattr(backend,'evaluate_candidates'):
            table=backend.evaluate_candidates(public_history,belief,unique,student=student,
                frozen_value=frozen_value,duals=duals,horizon=16,seeds=seeds)
        else:
            table=torch.stack([evaluate(plan,seeds) for plan in unique])
        if table.shape!=(len(unique),len(seeds)):
            raise ValueError('Incomplete physical scenario table')
        return table[indices],len(unique)
    search_scores,unique_search=scores_with_exact_duplicate_reuse(candidates,search)
    if not torch.isfinite(search_scores).all():raise ValueError('Nonfinite search score')
    # Preserve the seeded proposal order and its duplicate-allocation metadata.
    # The frozen P.6 teacher search ranks candidate *indices* without filtering
    # identical allocations. Deduplication here changes the target law and can
    # spuriously reject a legitimate low-diversity causal root.
    duplicate_map=getattr(public_history,'duplicates',tuple(range(32)))
    if len(duplicate_map)!=32:
        raise ValueError('Incomplete P candidate duplicate map')
    chosen=select_p_finalist_indices(search_scores)
    finalists=tuple(candidates[i] for i in chosen)
    validation_scores,unique_validation=scores_with_exact_duplicate_reuse(finalists,validation)
    if not torch.isfinite(validation_scores).all():raise ValueError('Nonfinite validation score')
    return PlanLabel(public_history,focal_cell,finalists,validation_scores,
        float(validation_scores[0].mean()),search,validation,iteration,dual_version,student_version,
        unique_search_roots=unique_search,unique_validation_roots=unique_validation)


def expert_iteration_objective(trace_logps,validation_scores,baseline_scores,reference_kl,
                               *,alpha=1.,temperature=.1):
    if validation_scores.ndim!=3 or validation_scores.shape[1:]!=(8,8):
        raise ValueError('Eight complete plans and eight independent validation scenarios required')
    if trace_logps.shape!=validation_scores.shape[:2] or baseline_scores.shape!=(len(trace_logps),):
        raise ValueError('Whole-trace plan/baseline dimensions disagree')
    if reference_kl.shape!=(len(trace_logps),) or alpha<0 or temperature<=0:
        raise ValueError('Independent unweighted reference KL required')
    if not all(torch.isfinite(x).all() for x in (trace_logps,validation_scores,baseline_scores,reference_kl)):
        raise ValueError('Nonfinite Expert Iteration inputs')
    advantage=(validation_scores.detach().mean(-1)-baseline_scores.detach()[:,None])/temperature
    weights=advantage.clamp(-20,20).softmax(-1).detach()
    loss=-(weights*trace_logps).sum(-1).mean()+alpha*reference_kl.mean()
    return loss,weights,float((advantage.abs()>20).double().mean())


class PlanLabelStore:
    def __init__(self):
        self.iterations={};self.dual_version=0

    def add(self,iteration,labels):
        labels=tuple(labels)
        if not labels or any(x.iteration!=iteration or x.dual_version!=self.dual_version for x in labels):
            raise ValueError('Labels must share current iteration and objective')
        if self.iterations and iteration<=max(self.iterations):raise ValueError('Stale iteration')
        self.iterations[iteration]=labels
        while len(self.iterations)>4:del self.iterations[min(self.iterations)]

    def change_duals(self,version):
        if version!=self.dual_version+1:raise ValueError('Nonsequential dual version')
        self.iterations.clear();self.dual_version=version

    def sample(self,count,generator):
        keys=sorted(self.iterations)
        if not keys:raise ValueError('No current-objective causal labels')
        result=[]
        for _ in range(count):
            key=keys[int(torch.randint(len(keys),(),generator=generator))]
            labels=self.iterations[key]
            result.append(labels[int(torch.randint(len(labels),(),generator=generator))])
        return result

    def state_dict(self):return dict(iterations=self.iterations,dual_version=self.dual_version)

    def load_state_dict(self,state):
        self.dual_version=int(state['dual_version']);self.iterations=dict(state['iterations'])
        if len(self.iterations)>4 or any(x.dual_version!=self.dual_version
            for labels in self.iterations.values() for x in labels):raise ValueError('Stale label checkpoint')
