"""Inference-only compatibility wrapper for the existing corrected R evaluator.

ARCHITECTURES: S, W and P student share 10-candidate RObservation ABI.
T requires the *40-UE* public state and is intentionally unsupported by the
R evaluator (which only passes a gathered observation). X is not complete.

The returned RTrace has NaN log-probability fields by design; this class
MUST NOT be used with R PPO replay or any policy-gradient learner.
"""
import torch
from torch import nn
from .common import bridge_only_rtrace
from .s_actor import SConditionalActor
from .w_actor import WWholeGroupActor
from .p_planning import PCausalStudent


class PortfolioInferenceAdapter(nn.Module):
    def __init__(self, architecture: str):
        super().__init__()
        self.architecture=architecture
        classes={'S':SConditionalActor,'W':WWholeGroupActor,'P':PCausalStudent}
        if architecture not in classes:
            raise ValueError('Only S, W, P can use the ten-UE R evaluator ABI')
        self.actor=classes[architecture]()

    @torch.no_grad()
    def forward(self, observation, *, greedy=True):
        if self.training or self.actor.training:
            raise RuntimeError('PortfolioInferenceAdapter is inference-only; call .eval()')
        if not greedy:
            raise ValueError('This audit adapter only permits fixed greedy evaluation')
        native=self.actor(observation,greedy=True)
        return bridge_only_rtrace(native)
