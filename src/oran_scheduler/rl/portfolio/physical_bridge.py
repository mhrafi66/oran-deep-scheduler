"""Strict causal bridge from *portfolio* policy traces into the existing physical PHY.

No new radio decoder, channel access, or scheduler reward path is introduced.
The conversion to RTrace is a physical-ABI adapter ONLY; all R probability
fields are deliberately NaN. Policy optimization must replay the original
portfolio actor and its native action tensor. This module is not a learner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from oran_scheduler.rl.phase6_r_actor import RObservation
from oran_scheduler.simulator.phase4_training_world import Phase4WorldState
from oran_scheduler.simulator.phase6_r_phy_bridge import bridge_r_action, RBridgedAction
from .common import PortfolioTrace, bridge_only_rtrace
from .t_subset import THierarchicalTrace
from .x_actor import XFullTrace


@dataclass(frozen=True)
class PortfolioPhysicalAction:
    """Result and immutable-by-convention native actor trace for bookkeeping.

    Native likelihood remains in .native; .physical is the exact production
    HARQ/CSI bridge result. NEVER optimize from .physical decision/RTrace.
    """
    architecture: str
    native: PortfolioTrace | THierarchicalTrace
    physical: RBridgedAction
    acting_local_ues: tuple[int, ...]


# The subset chooser T reuses R as a downstream allocator only in v0.2.
# That is explicitly NOT the final shared-encoder architecture T.
def bridge_portfolio_action(
    *, architecture: str,
    state: Phase4WorldState,
    observation: RObservation,
    trace: PortfolioTrace | THierarchicalTrace,
    reported_csi: object,
    local_to_global: Mapping[int, int],
    serving_cell_index: int,
    tx_power_w: float,
    noise_power_w: float,
    subcarriers_per_rbg: int,
    reported_interference_w: float = 0.,
    batch_index: int = 0,
    rbg_subcarrier_spans: tuple[tuple[int, int], ...] | None = None,
) -> PortfolioPhysicalAction:
    """Freeze a causal S/W/X/P or prototype T action using the audited R bridge.

    X requires a native full goal/bundle/residual trace derived from raw public
    packet and nominal-byte inputs (supplied to the actor, not to this bridge).

    A *single* radio boundary is shared by all architectures: the existing
    bridge merges reserved retries, validates identities, and freezes reported
    transmitters. No post-hoc action repair is permitted.
    """
    if architecture not in ('R', 'S', 'W', 'X', 'P', 'T'):
        raise ValueError('Only S/W/X/P and prototype T have complete allocation traces')
    if not isinstance(state, Phase4WorldState) or not isinstance(observation, RObservation):
        raise TypeError('Public state and causal observation required')
    if architecture == 'R':
        from oran_scheduler.rl.phase6_r_actor import RTrace
        if not isinstance(trace,RTrace):
            raise TypeError('R requires a native R trace')
        radio_trace = trace
    elif architecture == 'T':
        if not isinstance(trace, THierarchicalTrace):
            raise TypeError('T requires its exact subset and allocation trace')
        if trace.selected_ids != tuple(u for u in observation.candidate_ids if u >= 0):
            raise ValueError('T selected shortlist differs from frozen observation')
        native = trace.allocation_trace
        # T prototype's allocation_trace is a genuine RTrace; preserve its
        # log likelihood for T's exact joint subset+allocation learner only.
        from oran_scheduler.rl.phase6_r_actor import RTrace
        if not isinstance(native, RTrace):
            raise TypeError('T downstream action must be the R allocator trace')
        if not torch.allclose(trace.logp, trace.subset.logp+native.logp):
            raise ValueError('T joint likelihood does not factor into subset and allocation')
        radio_trace = native
    else:
        if not isinstance(trace, PortfolioTrace) or (architecture == 'X' and not isinstance(trace,XFullTrace)):
            raise TypeError('S/W/X/P require their native complete categorical trace')
        native = trace
        if trace.logp.ndim != 0 or trace.entropy.ndim != 0 or not bool(
                torch.isfinite(torch.stack((trace.logp,trace.entropy))).all()):
            raise ValueError('Portfolio categorical trace contains invalid likelihood')
        if not torch.allclose(trace.component_logps.sum(), trace.logp, atol=1e-5):
            raise ValueError('Portfolio log probability not equal to component sum')
        if trace.actions.device != observation.ue.device:
            raise ValueError('Policy action and radio observation devices disagree')
        radio_trace = bridge_only_rtrace(trace)
    # Never accidentally let R PPO consume fabricated probability fields.
    if architecture not in ('R','T') and not torch.isnan(radio_trace.logp):
        raise AssertionError('Physical ABI adapter unexpectedly has real R log probabilities')
    if radio_trace.decision.queue_ue_by_candidate != tuple(
            u for u in observation.candidate_ids if u >= 0):
        raise ValueError('Portfolio allocation shortlist identity mismatch')
    result = bridge_r_action(
        state=state,
        observation=observation,
        trace=radio_trace,
        reported_csi=reported_csi,
        local_to_global=local_to_global,
        serving_cell_index=serving_cell_index,
        tx_power_w=tx_power_w,
        noise_power_w=noise_power_w,
        subcarriers_per_rbg=subcarriers_per_rbg,
        reported_interference_w=reported_interference_w,
        batch_index=batch_index,
        rbg_subcarrier_spans=rbg_subcarrier_spans,
    )
    return PortfolioPhysicalAction(
        architecture=architecture,
        native=trace,
        physical=result,
        acting_local_ues=tuple(u for u in observation.candidate_ids if u >= 0),
    )
