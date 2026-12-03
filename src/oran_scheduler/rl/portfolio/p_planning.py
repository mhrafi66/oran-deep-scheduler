"""P: strict *causal belief* planning boundary and expert-iteration targets.

The scenario evaluator is injected, not guessed. This module refuses to use
true future channel/arrivals, live-world RNG state, or hidden decode outcomes.
The physical belief is gated by held-out forecasts before student fitting.
"""
from dataclasses import dataclass
from typing import Callable
import torch


@dataclass(frozen=True)
class CausalBelief:
    observation_tti: int
    public_report_tti: int
    particle_states: torch.Tensor
    log_weights: torch.Tensor
    source: str

    def validate(self):
        if self.public_report_tti>self.observation_tti or self.public_report_tti<0:
            raise ValueError('Future report leakage')
        if self.particle_states.ndim<2 or self.particle_states.shape[0]!=128:
            raise ValueError('P needs 128 independent belief particles')
        if not bool(torch.isfinite(self.particle_states).all()):
            raise ValueError('Nonfinite causal particles')
        if self.log_weights.shape!=(128,) or not bool(torch.isfinite(self.log_weights).all()):
            raise ValueError('Invalid particle weights')
        if not self.source.startswith('causal_prior:'):
            raise ValueError('Belief must be regenerated from independent causal prior')

    def effective_sample_size(self):
        self.validate()
        probs=torch.softmax(self.log_weights,dim=0)
        return (1/probs.square().sum()).item()


def teacher_weights(validation_returns:torch.Tensor,temperature:float=1.):
    """Stopped-gradient plan weights from independent validation scenarios.

    Input [candidate,validation_particle]. Candidate search scores must not be
    reused for the final weights; caller supplies independently sampled scores.
    """
    if validation_returns.ndim!=2 or validation_returns.shape[1]<2 or temperature<=0:
        raise ValueError('Expected heldout per-candidate scenario returns')
    if not bool(torch.isfinite(validation_returns).all()):
        raise ValueError('Nonfinite simulated return')
    return torch.softmax(validation_returns.detach().mean(-1)/temperature,dim=0)


def expert_iteration_loss(student_trace_logps,validation_returns,temperature=1.):
    """Whole-trace distillation; never per-RBG marginal imitation."""
    weights=teacher_weights(validation_returns,temperature)
    if student_trace_logps.shape!=weights.shape:
        raise ValueError('Candidate trace/log-prob alignment required')
    return -(weights*student_trace_logps).sum()


def assert_independent_scenario_seeds(search_seeds, validation_seeds, live_seed):
    a=set(int(s) for s in search_seeds)
    b=set(int(s) for s in validation_seeds)
    physical=lambda values:{v%(2**31-1) for v in values}
    if (not a or not b or a&b or int(live_seed) in a|b or physical(a)&physical(b)
            or int(live_seed)%(2**31-1) in physical(a|b) or len(physical(a|b))!=len(search_seeds)+len(validation_seeds)):
        raise ValueError('Causal search/validation/live RNG families must be disjoint')

from .s_actor import SConditionalActor

class PCausalStudent(SConditionalActor):
    """Deployable conditional student uses S's exact 16-stage trace law.

    This intentionally has NO private-channel planner attached. An expert
    iteration runner must provide independently validated causal labels.
    """
    pass
