"""Exact teacher-forced replay of native S/W/X/P/T scheduling action traces.

This is the *policy* replay boundary, not the physical next-state collector.
A physical allocation is many-to-one in trace space: never recover its native
sampling probability by reverse-engineering the final slot matrix.
"""
from __future__ import annotations
import torch
from .s_actor import SConditionalActor
from .w_actor import WWholeGroupActor
from .x_actor import XCompletionBundleActor,XPublicAux
from .p_planning import PCausalStudent
from .t_subset import TTwoLevelPrototype


def replay_native_trace(architecture:str,actor,observation,old_trace,*,
                        x_aux:XPublicAux|None=None,required_retries=()):
    """Replay recorded native choices under a *new* differentiable policy.

    Caller supplies the exact causal old observation, fixed/public X auxiliary
    inputs, old genuine trace and mandatory retry identities. Frozen behavior
    logp should come from old_trace.logp.detach(), never a new sampler.
    """
    if architecture=='R':
        from oran_scheduler.rl.phase6_r_actor import RRelationalActor
        if not isinstance(actor,RRelationalActor):
            raise TypeError('R requires native R actor')
        live=actor.rollout(observation,actions=old_trace.actions)
    elif architecture=='S':
        if not isinstance(actor,SConditionalActor) or isinstance(actor,PCausalStudent):
            raise TypeError('S requires SConditionalActor')
        if x_aux is not None or required_retries:raise ValueError('S unexpected aux/retry input')
        live=actor(observation,actions=old_trace.actions)
    elif architecture=='P':
        if not isinstance(actor,PCausalStudent):raise TypeError('P requires causal student')
        if x_aux is not None or required_retries:raise ValueError('P unexpected aux/retry input')
        live=actor(observation,actions=old_trace.actions)
    elif architecture=='W':
        if not isinstance(actor,WWholeGroupActor):raise TypeError('W requires group actor')
        if x_aux is not None or required_retries:raise ValueError('W unexpected aux/retry input')
        live=actor(observation,groups=old_trace.actions)
    elif architecture=='X':
        if not isinstance(actor,XCompletionBundleActor) or x_aux is None or required_retries:
            raise TypeError('X requires completion actor and exact causal X auxiliary inputs')
        live=actor(observation,x_aux,
             goal_actions=old_trace.goal_actions,
             bundle_actions=old_trace.bundle_actions,
             residual_actions=old_trace.actions)
        if (live.proposals!=old_trace.proposals or not torch.equal(live.goal_masks,old_trace.goal_masks)
                or not torch.equal(live.legal_masks,old_trace.legal_masks)
                or not torch.equal(live.genuine_components,old_trace.genuine_components)):
            raise ValueError('X replay changed proposal order or conditional action support')
    elif architecture=='T':
        if not isinstance(actor,TTwoLevelPrototype) or x_aux is not None:
            raise TypeError('T requires full-pool actor and no X inputs')
        live=actor(observation,subset=old_trace.subset.chosen,
            allocation_actions=old_trace.allocation_trace.actions,
            required_retries=required_retries)
    else:
        raise ValueError('Unknown architecture')

    old_alloc=(old_trace.allocation_trace.allocation if architecture=='T' else old_trace.allocation)
    live_alloc=(live.allocation_trace.allocation if architecture=='T' else live.allocation)
    if not torch.equal(old_alloc.candidate_by_user_slot,live_alloc.candidate_by_user_slot):
        raise ValueError('Native replay produced a different physical allocation')
    old_ids=(old_trace.selected_ids if architecture=='T' else old_trace.decision.queue_ue_by_candidate)
    new_ids=(live.selected_ids if architecture=='T' else live.decision.queue_ue_by_candidate)
    if old_ids!=new_ids:
        raise ValueError('Native replay changed stable UE identities')
    if not bool(torch.isfinite(live.logp)):
        raise ValueError('Replayed log probability nonfinite')
    return live
