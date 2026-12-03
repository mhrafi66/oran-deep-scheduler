"""World-state -> causal portfolio allocation -> existing PHY bridge.

Common 21-cell simulator can invoke this adapter for physical-time evaluation.
It **does not** advance simulation time, decode PHY, generate reward, or train.
For X the raw EDF prefix and reported nominal payload must be supplied by the
public queue/report provider: the actor's normalized inputs are not reversible.
"""
from __future__ import annotations
from dataclasses import dataclass,replace,fields
import torch
from typing import Mapping, Sequence
from torch import nn
from oran_scheduler.rl.phase6_r_actor import RObservation, from_phase4
from oran_scheduler.simulator.phase4_training_world import Phase4WorldState
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from .physical_bridge import PortfolioPhysicalAction,bridge_portfolio_action
from .x_actor import XCompletionBundleActor,XPublicAux,x_public_aux_from_state
from .t_subset import TTwoLevelPrototype


@dataclass(frozen=True)
class PortfolioWorldStep:
    architecture: str
    observation: RObservation
    physical_action: PortfolioPhysicalAction
    x_aux: XPublicAux | None = None  # exact published replay inputs; X only


def act_portfolio_world(*, architecture:str,actor:nn.Module,
                        state:Phase4WorldState,reported_csi:object,
                        local_to_global:Mapping[int,int],serving_cell_index:int,
                        tx_power_w:float,noise_power_w:float,
                        subcarriers_per_rbg:int,shortlist:Sequence[int]=(),
                        x_aux:XPublicAux|None=None,x_rates:torch.Tensor|None=None,
                        x_rate_source:str="",x_data_re_per_rbg:float=156.,greedy:bool=True,
                        generator=None,reported_interference_w:float=0.,
                        batch_index:int=0,rbg_subcarrier_spans=None,conditional_actions=None)->PortfolioWorldStep:
    """Bind public full-pool observation and native actor trace to the real PHY.

    Retry shortlisting is physically mandatory for all architectures. In T,
    forced retries are taken out of the stochastic subset universe; their
    membership is probability-one but still counts against the shortlist cap.
    In X, raw public byte targets are an *explicit* required input.
    """
    if architecture not in ('R','S','W','X','P','T'):
        raise ValueError('Unknown Phase-IV portfolio architecture')
    if not isinstance(state,Phase4WorldState):
        raise TypeError('Expected public Phase4WorldState')
    state.require_training_ready()
    mandatory=tuple(int(r.ue_index) for r in state.retry_reservations)
    try:
        device=next(actor.parameters()).device
    except StopIteration:
        raise TypeError('Portfolio actor has no parameters/device')
    def to_actor_device(full):
        updates={f.name:getattr(full,f.name).to(device) for f in fields(full)
                 if isinstance(getattr(full,f.name),torch.Tensor)}
        return replace(full,**updates)
    if conditional_actions is not None and architecture not in ('R','S','W','P','T'):
        raise ValueError('Architecture has no supported explicit native action input')
    if architecture=='T':
        if not isinstance(actor,TTwoLevelPrototype):
            raise TypeError('T full-pool prototype actor required')
        if shortlist:
            raise ValueError('T must choose its own shortlist; no PF-provided shortlist')
        full=to_actor_device(state.tensors)
        extra = {}
        if conditional_actions is not None:
            if not isinstance(conditional_actions, dict) or set(conditional_actions) != {'subset', 'allocation_actions'}:
                raise ValueError('T explicit action requires optional subset and downstream actions')
            extra = conditional_actions
        trace=actor(full,greedy=greedy,generator=generator,
                    required_retries=mandatory, **extra)
        observation=from_phase4(full,trace.selected_ids)
    else:
        if architecture=='X' and (not isinstance(actor,XCompletionBundleActor) or (x_aux is None and x_rates is None)):
            raise TypeError('X requires XCompletionBundleActor and public X inputs/rates')
        if architecture!='X' and (x_aux is not None or x_rates is not None):
            raise ValueError('X public bundle inputs must not leak to other policies')
        ids=shortlist_with_required_retries(state,tuple(int(u) for u in shortlist))
        observation=from_phase4(state.tensors,ids).to(device)
        if architecture=='X':
            if x_aux is None:
                x_aux=x_public_aux_from_state(state=state,obs=observation,
                    reported_rates=x_rates,rate_source=x_rate_source,
                    data_re_per_rbg=x_data_re_per_rbg)
            elif x_aux.raw_prefix_bytes.device!=device:
                raise ValueError('X explicit public aux/device mismatch')
        trace=(actor(observation,x_aux,greedy=greedy,generator=generator)
               if architecture=='X' else (actor.rollout if architecture=='R' and conditional_actions is not None else actor)(observation,greedy=greedy,generator=generator,
               **({('groups' if architecture=='W' else 'actions'):conditional_actions}
                  if conditional_actions is not None else {})))
    physical=bridge_portfolio_action(
        architecture=architecture,state=state,observation=observation,trace=trace,
        reported_csi=reported_csi,local_to_global=local_to_global,
        serving_cell_index=serving_cell_index,tx_power_w=tx_power_w,
        noise_power_w=noise_power_w,subcarriers_per_rbg=subcarriers_per_rbg,
        reported_interference_w=reported_interference_w,batch_index=batch_index,
        rbg_subcarrier_spans=rbg_subcarrier_spans)
    return PortfolioWorldStep(architecture,observation,physical,
                              x_aux if architecture=='X' else None)
