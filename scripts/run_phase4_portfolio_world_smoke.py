#!/usr/bin/env python3
"""Untrained S/W/X/P/T real PHY smoke via a shared 21-BS *corrected* packet world.

No training or PPO replay. No completion prediction rewards. Only short static
three-cell 18-PRB channel; this is NOT a Phase-IV 21-active-cell benchmark.
Existing SU-PF is a reported-CSI single-UE reference, not Nokia MU PF-Greedy.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import torch

from run_phase6_r_competitive_eval import build_shared_radio,make_network,silent,evaluate_policy
from oran_scheduler.simulator.phase4_training_world import Phase4CohortConfig
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival
from oran_scheduler.simulator.phase4_coupled_phy import SilentCell
from oran_scheduler.rl.portfolio.world_policy import act_portfolio_world
from oran_scheduler.rl.portfolio.physical_trajectory import (
    PortfolioPhysicalTrajectoryCollector, PortfolioRecordedDecision,
)
from oran_scheduler.rl.portfolio.physical_returns import (
    completed_cohort_targets, assert_original_packet_reward_reconciles,
)
from oran_scheduler.rl.portfolio.w_value_critic import capture_w_causal_value_frame
from oran_scheduler.rl.portfolio.s_actor import SConditionalActor
from oran_scheduler.rl.portfolio.w_actor import WWholeGroupActor
from oran_scheduler.rl.portfolio.x_actor import XCompletionBundleActor
from oran_scheduler.rl.portfolio.p_planning import PCausalStudent
from oran_scheduler.rl.portfolio.t_subset import TTwoLevelPrototype

from oran_scheduler.rl.phase6_r_actor import RRelationalActor
ACTORS={'R':RRelationalActor,'S':SConditionalActor,'W':WWholeGroupActor,'X':XCompletionBundleActor,
        'P':PCausalStudent,'T':TTwoLevelPrototype}
PREFIX_COUNT={'R':8,'S':16,'W':1,'X':16,'P':16,'T':9}


def portfolio_shortlist(architecture: str, candidate_ids=(0, 1)) -> tuple[int, ...]:
    """Only T constructs its own 40-UE shortlist; X requires the PF shortlist."""
    if architecture not in ACTORS:
        raise ValueError('Unknown portfolio architecture')
    return () if architecture == 'T' else tuple(int(x) for x in candidate_ids)


@torch.no_grad()
def evaluate_portfolio(*,arch,actor,seed,active_cells,packet_bytes,H,report,rates,power,noise,
                       greedy=True,record_evidence=False,return_trajectory=False,
                       capture_w_value_frames=False, capture_x_value_frames=False,
                       frozen_service_duals=None, service_dual_version=0,
                       capture_full_value_frames=False):
    if capture_w_value_frames and (arch != 'W' or not return_trajectory):
        raise ValueError('Training-only W value capture requires W physical trajectory return')
    if capture_x_value_frames and (arch != 'X' or not return_trajectory or capture_w_value_frames):
        raise ValueError('Training-only X value capture requires X physical trajectory return')
    value_frames=[]
    full_frames=[]
    if capture_full_value_frames and not return_trajectory:
        raise ValueError("Full frames require native trajectory")
    from oran_scheduler.rl.portfolio.network_models import capture_public_frame
    device=str(H.device)
    clock=Phase4CohortConfig(injection_ttis=5,max_deadline_ttis=4,max_ack_delay_ttis=2)
    network,cells=make_network(seed,active_cells,report,power,noise,clock,device,
                                align_grant_re=True,zero_prices=True)
    # Preserve Phase IV's 40 user + 3 class prices in the PUBLIC actor/critic
    # observation for the entire physical cohort. A new simulator is created
    # per episode; no prices change after network.reset().
    if frozen_service_duals is not None:
        frozen = torch.as_tensor(frozen_service_duals, dtype=torch.float64, device='cpu')
        if (frozen.shape != (21, 43) or not bool(torch.isfinite(frozen).all())
                or bool((frozen < 0).any()) or bool((frozen > 20).any())):
            raise ValueError('Expected bounded 21-cell by 43-service-cost frozen duals')
        for cid in range(21):
            cells[cid].world.dual.initialize_frozen(
                [frozen[cid].tolist()], version=service_dual_version)
    offer=lambda:tuple(FlowPacketArrival(u,'critical',packet_bytes) for u in (0,1))
    network.reset(initial_arrivals={cid:offer() for cid in range(active_cells)})
    if capture_w_value_frames or capture_x_value_frames:
        value_frames.append(capture_w_causal_value_frame(network.states))
    if capture_full_value_frames:
        full_frames.append(capture_public_frame(network.states))
    decisions={};transmissions={}
    for cid in range(21):
        decisions[cid],transmissions[cid]=silent(cid,0,device)
    warm=network.step(decisions=decisions,transmissions=transmissions,current_h_freq=H)
    assert warm.physical_tti==0 and not warm.terminated
    collector=PortfolioPhysicalTrajectoryCollector(arch) if (record_evidence or return_trajectory) else None
    if collector is not None:
        collector.append(warm)  # warmup feedback matters (no fabricated actor)
    native_stochastic_components=0
    native_actions_with_grants=0
    native_logp_sum=0.
    assigned=0;mu=0;tail_txs=0
    for t in range(1,clock.total_ttis):
        decisions={};transmissions={};prefix_counts={};recorded={}
        if capture_full_value_frames:
            full_frames.append(capture_public_frame(network.states))
        if capture_w_value_frames or capture_x_value_frames:
            value_frames.append(capture_w_causal_value_frame(network.states))
        for cid in range(21):
            decisions[cid],transmissions[cid]=silent(cid,t,device)
        last_service=clock.injection_ttis+clock.max_deadline_ttis-2
        if t<=last_service:
            for cid in range(active_cells):
                state=network.states[cid]
                assert state.tti_index==t and state.tensors.report_tti==t-1
                mapping={u:2*cid+u for u in (0,1)}
                kwargs=dict(architecture=arch,actor=actor,state=state,
                    reported_csi=report,local_to_global=mapping,
                    serving_cell_index=cid,tx_power_w=power,noise_power_w=noise,
                    subcarriers_per_rbg=12,greedy=greedy)
                if arch=='X':
                    full_rates=torch.zeros((40,18),device=H.device,dtype=rates.dtype)
                    full_rates[:2]=rates[2*cid:2*cid+2]
                    kwargs.update(x_rates=full_rates,
                        x_rate_source='published:initial-ideal-svd-solo-se',
                        x_data_re_per_rbg=156.)
                # X also needs the PF+HARQ shortlist. Previously the elif
                # skipped it for X, silently passing an EMPTY shortlist!
                if arch!='T':
                    kwargs['shortlist']=portfolio_shortlist(arch)
                outcome=act_portfolio_world(**kwargs)
                if collector is not None:
                    # Capture native policy choices + *public* inputs BEFORE PHY.
                    snapshot=PortfolioRecordedDecision.capture(
                        state=state,step=outcome)
                    recorded[cid]=snapshot
                    native_stochastic_components+=int(snapshot.genuine.sum().item())
                    native_actions_with_grants+=int(bool((
                        outcome.physical_action.native.allocation_trace.allocation.candidate_by_user_slot>=0
                        if arch=='T' else
                        outcome.physical_action.native.allocation.candidate_by_user_slot>=0
                    ).any()))
                    native_logp_sum+=float(snapshot.old_logp)
                dec=outcome.physical_action.physical.decision
                tx=outcome.physical_action.physical.transmission
                if not bool((dec.allocation.candidate_by_user_slot>=0).any()):
                    dec,tx=silent(cid,t,device)
                matrix=dec.allocation.candidate_by_user_slot
                assigned+=int((matrix>=0).sum().item())
                mu+=int(((matrix>=0).sum(0)>1).sum().item())
                if t>=clock.injection_ttis and not isinstance(tx,SilentCell):
                    tail_txs+=1
                decisions[cid],transmissions[cid]=dec,tx
                prefix_counts[cid]=PREFIX_COUNT[arch]
        arrivals={cid:offer() for cid in range(active_cells)} if t in (1,2,3) else None
        transition=network.step(decisions=decisions,transmissions=transmissions,
                    current_h_freq=H,next_arrivals=arrivals,prefix_counts=prefix_counts)
        assert transition.physical_tti==t
        if collector is not None:
            collector.append(transition,actors=recorded)
        assert transition.terminated==(t==clock.total_ttis-1)
        assert all(transition.cells[c].scheduled.scheduled_tb_count==0
                   for c in range(active_cells,21))
    offered=timely=failed=acks=nacks=0
    fractions=[]
    for cid in range(active_cells):
        cell=cells[cid].world
        assert cell.closed is not None and len(cell.closed.costs)==43
        totals=cell.packet_world.totals()
        expected=4*2*packet_bytes
        assert totals['offered_original_bytes']==expected
        assert totals['pending_harq']==totals['unresolved_original_bytes']==0
        assert totals['timely_original_bytes']+totals['failed_original_bytes']==expected
        offered+=totals['offered_original_bytes'];timely+=totals['timely_original_bytes']
        failed+=totals['failed_original_bytes'];acks+=totals['acks'];nacks+=totals['nacks']
        for u in (0,1):
            records=[r for r in cell.packet_world.records() if r.offer.ue_index==u]
            assert len(records)==4
            fractions.append(sum(r.timely_completion_ack_tti is not None for r in records)/4.)
    denom=len(fractions)*sum(x*x for x in fractions)
    jain=sum(fractions)**2/denom if denom else 0.
    evidence=None
    if collector is not None:
        trajectory=collector.freeze(require_terminal=True)
        feedback=trajectory.physical_feedback  # [T,21,1+43], real barrier output
        # The CLI smoke retains zero prices; the opt-in training driver passes
        # a frozen, published 43-price vector per cell for the whole cohort.
        return_duals = (torch.zeros(21,43,dtype=torch.float64)
                        if frozen_service_duals is None else frozen)
        returns=completed_cohort_targets(trajectory,return_duals)
        assert_original_packet_reward_reconciles(returns,timely)
        evidence={
            'complete_cohort_return_target_validated':True,
            'return_target_duals':('zero (diagnostic smoke only)' if frozen_service_duals is None
                                  else f'frozen-physical-duals-version-{service_dual_version}'),
            'world_return_tti0_zero_duals':float(returns.world_returns[0]),
            'raw_world_reward_sum':float(returns.feedback[:,:,0].sum()),
            'physical_feedback_shape':list(feedback.shape),
            'recorded_actor_ttis':list(trajectory.actor_ttis),
            'recorded_actor_decisions':int(trajectory.actor_presence.sum().item()),
            'native_genuine_components':native_stochastic_components,
            'native_decisions_with_nonempty_allocations':native_actions_with_grants,
            'native_logp_sum':native_logp_sum,
            'real_feedback_reward_sum':float(feedback[:,:,0].sum().item()),
            'real_feedback_positive_ttis':[int(i) for i in range(feedback.shape[0])
                    if bool((feedback[i,:,0]>0).any())],
            'real_feedback_cost_sum':float(feedback[:,:,1:].sum().item()),
        }
    row = dict(policy=f'{arch}_{"GREEDY" if greedy else "SAMPLED"}_UNTRAINED',
        action_mode="greedy" if greedy else "sampled",physical_evidence=evidence,
        offered_bytes=offered,timely_bytes=timely,
        failed_bytes=failed,delivery_fraction=timely/offered,acks=acks,nacks=nacks,
        packet_completion_jain=jain,mu_mimo_rbgs=mu,
        scheduled_user_rbg_assignments=assigned,tail_tx_cell_ttis=tail_txs,
        physical_ttis=clock.total_ttis)
    # Training-only caller explicitly opts into live native trajectory. The
    # normal JSON smoke remains schema-compatible and never serializes graphs.
    if capture_full_value_frames:
        return row, trajectory, tuple(full_frames)
    if capture_w_value_frames or capture_x_value_frames:
        if len(value_frames) != clock.total_ttis:
            raise ValueError("Missing predecision causal value frames")
        return row, trajectory, tuple(value_frames)
    return (row, trajectory) if return_trajectory else row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architectures',nargs='+',choices=sorted(ACTORS),default=['S'])
    parser.add_argument('--seed',type=int,default=20490017)
    parser.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    parser.add_argument('--packet-bytes',type=int,choices=(64,128,256),default=64)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--action-mode',choices=('greedy','sampled'),default='greedy',
                        help='Sample native stochastic policies to detect zero-service exploration')
    parser.add_argument('--record-physical-evidence',action='store_true',
                        help='Capture real 21-cell ACK/cost feedback and replayable native traces')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Must run on a Slurm-allocated cuda:0 GPU; not login CPU')
    if args.out.exists():
        raise FileExistsError('Refusing to overwrite portfolio physical evidence')
    torch.set_num_threads(min(4,int(os.environ.get('OMP_NUM_THREADS','4'))))
    device='cuda:0'
    H,report,rates,power,noise=build_shared_radio(args.seed,args.active_cells,device)
    rows=[]
    with torch.no_grad():
        pf=evaluate_policy(name='SU_PF_reported',actor=None,seed=args.seed,
            active_cells=args.active_cells,packet_bytes=args.packet_bytes,
            H=H,report=report,rates=rates,power=power,noise=noise,
            serve_tail=True,align_grant_re=True,zero_prices=True)
        rows.append(pf)
        print('PORTFOLIO_WORLD_PHY_POLICY',pf['policy'],pf['timely_bytes'],flush=True)
        for arch in args.architectures:
            torch.manual_seed(args.seed+ord(arch))
            actor=ACTORS[arch]().to(device).eval()
            row=evaluate_portfolio(arch=arch,actor=actor,seed=args.seed,
                active_cells=args.active_cells,packet_bytes=args.packet_bytes,
                H=H,report=report,rates=rates,power=power,noise=noise,
                greedy=(args.action_mode=='greedy'),
                record_evidence=args.record_physical_evidence)
            rows.append(row)
            print('PORTFOLIO_WORLD_PHY_POLICY',row['policy'],row['timely_bytes'],flush=True)
            del actor;gc.collect();torch.cuda.empty_cache()
    assert all(row['offered_bytes']==rows[0]['offered_bytes'] for row in rows)
    assert all(row['timely_bytes']+row['failed_bytes']==row['offered_bytes'] for row in rows)
    output={'schema':'phase4-portfolio-untrained-world-smoke-v1',
            'note':'Actor weights are random; NOT research evidence of scheduling quality',
            'seed':args.seed,'architectures':args.architectures,
            'packet_bytes':args.packet_bytes,'active_cells':args.active_cells,
            'action_mode':args.action_mode,
            'real_physical_evidence_recorded':args.record_physical_evidence,
            'results':rows}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')
    print('PORTFOLIO_ALL_FIVE_WORLD_SMOKE_COMPLETE',json.dumps({
        'out':str(args.out),'policies':[row['policy'] for row in rows]}),flush=True)

if __name__=='__main__':main()
