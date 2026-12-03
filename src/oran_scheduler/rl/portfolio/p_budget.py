"""Auditable P.6 compute-cost contract, not a substitute for physical profiling.

The reusable teacher reconstructs one packet-world prefix per scenario seed. Sequential
particle likelihoods do not advance a network packet world.
This conservative count does not discount SINR-cache hits or duplicate plans.
Ignoring this repeated prefix replay substantially understates compute costs.
"""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class PlanningBudget:
    actual_student_ttis: int
    label_roots: int
    belief_particles: int
    proposals: int
    search_scenarios: int
    validation_finalists: int
    validation_scenarios: int
    lookahead_ttis: int
    historical_replay_ttis: int
    prior_likelihood_boundaries_upper: int
    physical_lookahead_ttis: int
    total_scenario_ttis: int
    cohort_iterations: int

    def as_dict(self):
        return asdict(self)


def label_root_indices(*, actual_ttis=2048, labels=128, min_root=2):
    """One deterministic evenly spaced proposal; no labels beyond actual data."""
    if (not all(type(x) is int for x in (actual_ttis, labels, min_root)) or
        actual_ttis<1 or min_root<0 or labels<1 or labels>actual_ttis-min_root):
        raise ValueError('Invalid P label-state coverage request')
    size=actual_ttis-min_root
    # Center-of-bin sampling makes label roots distributed through a rollout
    # without using any future observations to select favorable states.
    result=tuple(min_root+(2*i+1)*size//(2*labels) for i in range(labels))
    if len(set(result))!=labels or result[-1]>=actual_ttis:
        raise AssertionError('Nonunique or future P label-state index')
    return result


def estimate_p_budget(*, actual_ttis=2048, labels=128, lookahead=16,
                      iterations=50, min_root=2, physical_ttis=4624):
    if type(lookahead) is not int or not 1<=lookahead<=16:
        raise ValueError('P.6 limits planning horizon to 16 physical TTIs')
    if type(iterations) is not int or iterations<1:
        raise ValueError('Invalid P iteration budget')
    if type(physical_ttis) is not int or physical_ttis<actual_ttis:
        raise ValueError('Physical horizon must cover all actual student TTIs')
    roots=label_root_indices(actual_ttis=actual_ttis,labels=labels,min_root=min_root)
    # P.6: 128 hypotheses, 32*8 search evaluations, 8*8 validation evaluations.
    particles=128
    proposals=32
    search=8
    finalists=8
    validation=8
    scenarios=proposals*search+finalists*validation
    replay=sum(t*(search+validation) for t in roots)
    prior_upper=(roots[-1]+1)*particles
    look=sum(scenarios*min(lookahead,physical_ttis-t) for t in roots)
    return PlanningBudget(actual_ttis,labels,particles,proposals,search,finalists,
        validation,lookahead,replay,prior_upper,look,replay+look,iterations)
