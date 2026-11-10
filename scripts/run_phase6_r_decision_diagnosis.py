#!/usr/bin/env python3
"""READ-ONLY Architecture R action sensitivity + SU-cap physical ablation.

Uses the already GPU-accepted competitive evaluation interface. Both
checkpoints, reported CSI, topology seed, traffic offers, and hidden channel
are matched. R-SU-cap is a post-hoc ablation, NOT a separately trained policy.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import torch

import run_phase6_r_competitive_eval as existing
from oran_scheduler.rl.phase6_r_actor import RRelationalActor, from_phase4
from oran_scheduler.simulator.phase4_training_world import Phase4CohortConfig
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival


class SingleUserCap(torch.nn.Module):
    """Ablate only additional *new-data* UE selections on each RBG.

    The original actor still selects stage 0, including STOP. Later stages
    replay legal STOP actions. Existing mandatory HARQ reservations are handled
    outside this actor in the accepted physical bridge.
    """
    def __init__(self, actor: RRelationalActor):
        super().__init__()
        self.actor = actor

    def forward(self, obs, *, greedy=True):
        if not greedy:
            raise ValueError('This diagnostic explicitly uses deterministic greedy evaluation')
        full = self.actor(obs, greedy=True)
        actions = full.actions.detach().clone()
        actions[1:, :] = 0  # STOP is always legal and absorbing
        su = self.actor.rollout(obs, actions=actions)
        assert torch.equal(su.actions[0], full.actions[0])
        assert not bool((su.actions[1:] != 0).any())
        assert torch.equal(full.allocation.candidate_by_user_slot[0],
                           su.allocation.candidate_by_user_slot[0])
        return su


def first_stage(actor, obs):
    used = torch.zeros((18, 10), dtype=torch.bool, device=obs.ue.device)
    stopped = torch.zeros(18, dtype=torch.bool, device=obs.ue.device)
    legal = actor._legal(obs, used, stopped)
    raw = actor.decoder(obs, actor.encoder(obs), used, 0)
    logits = raw.masked_fill(~legal, -1e9)
    assert logits.shape == (18, 11)
    probs = torch.softmax(logits, -1)
    greedy = logits.argmax(-1)
    valid = legal[:,1:].any(-1)
    return dict(raw=raw, logits=logits, probs=probs, greedy=greedy,
                legal=legal, valid=valid)


@torch.no_grad()
def probe(*, original, trained, H, report, seed, active_cells,
          packet_bytes, power, noise):
    from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
    clock = Phase4CohortConfig(injection_ttis=5, max_deadline_ttis=4,
                               max_ack_delay_ttis=2)
    network, _ = existing.make_network(seed, active_cells, report, power,
                                        noise, clock, str(H.device))
    offer = lambda: tuple(FlowPacketArrival(u,'critical',packet_bytes) for u in (0,1))
    network.reset(initial_arrivals={cid:offer() for cid in range(active_cells)})
    decisions, transmissions = {}, {}
    for cid in range(21):
        decisions[cid],transmissions[cid] = existing.silent(cid, 0, str(H.device))
    warm = network.step(decisions=decisions, transmissions=transmissions,
                        current_h_freq=H)
    assert warm.physical_tti == 0
    rows = []
    for cid in range(active_cells):
        state=network.states[cid]
        assert state.tti_index == 1 and state.tensors.report_tti == 0
        state.require_training_ready()
        candidates=shortlist_with_required_retries(state,(0,1))
        obs=from_phase4(state.tensors,candidates).to(H.device)
        b=first_stage(original,obs)
        t=first_stage(trained,obs)
        assert torch.equal(b['legal'],t['legal'])
        valid=b['valid']
        a=original(obs,greedy=True)
        z=trained(obs,greedy=True)
        count=int(valid.sum())
        # The original full eight-stage actions are compared, not only stage 0.
        rows.append(dict(
            cell=cid, available_rbgs=count,
            stage0_different=int(((b['greedy']!=t['greedy']) & valid).sum()),
            full_trace_different=int((a.actions!=z.actions).sum()),
            original_mu_rbgs=int(((a.actions>0).sum(0)>1).sum()),
            trained_mu_rbgs=int(((z.actions>0).sum(0)>1).sum()),
            stop_at_stage0_original=int(((b['greedy']==0)&valid).sum()),
            stop_at_stage0_trained=int(((t['greedy']==0)&valid).sum()),
            max_first_stage_logit_delta=float((b['raw']-t['raw']).abs().max()),
            max_first_stage_prob_delta=float((b['probs']-t['probs']).abs().max()),
            original_stage_logp=float(a.stage_logp.sum()),
            trained_logp_of_original_actions=float(
                trained.rollout(obs,actions=a.actions).stage_logp.sum()),
        ))
    return rows


def parse_args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenarios',type=int,default=3)
    ap.add_argument('--active-cells',type=int,choices=(2,3),default=3)
    ap.add_argument('--seed',type=int,default=20271101)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--baseline',type=Path,
        default=Path.home()/'ORAN_PhaseVI_R_5E1_first_update.pt')
    ap.add_argument('--trained',type=Path,
        default=Path.home()/'ORAN_PhaseVI_R_5E2_campaign/latest.pt')
    ap.add_argument('--resume',action='store_true')
    return ap.parse_args()


def main():
    args=parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('An allocated CUDA GPU is required for real Sionna PHY')
    if args.scenarios<1 or args.seed<0:
        raise ValueError('Invalid scenario count or seed')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    baseline=args.baseline.expanduser().resolve()
    trained=args.trained.expanduser().resolve()
    hashes={'original':existing.sha(baseline),'trained':existing.sha(trained)}
    original_state,trained_state=existing.read_actors(baseline,trained)
    original=RRelationalActor().to('cuda:0').eval()
    original.load_state_dict(original_state,strict=True)
    learned=RRelationalActor().to('cuda:0').eval()
    learned.load_state_dict(trained_state,strict=True)
    su_cap=SingleUserCap(learned).eval()
    out=args.out_dir.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    records=out/'diagnostic_scenarios.jsonl'
    rows=[]
    if records.exists():
        if not args.resume:
            raise FileExistsError(f'Results already exist, pass --resume: {records}')
        rows=[json.loads(line) for line in records.read_text().splitlines() if line.strip()]
    if len(rows)>args.scenarios:
        raise ValueError('Cannot resume fewer scenarios than previously evaluated')
    for i,r in enumerate(rows):
        if (r['index'],r['seed'],r['active_cells'],r['checkpoint_sha256']) != (
            i,args.seed+1009*i,args.active_cells,hashes):
            raise ValueError('Resume mismatch: seed, checkpoint or active-cell configuration')
    for i in range(len(rows),args.scenarios):
        seed=args.seed+1009*i
        packet_bytes=(64,128,256)[i%3]
        print('R_DIAG_START',i,seed,args.active_cells,packet_bytes,flush=True)
        with torch.no_grad():
            H,report,rates,power,noise=existing.build_shared_radio(
                seed,args.active_cells,'cuda:0')
            sensitivity=probe(original=original,trained=learned,H=H,report=report,
                seed=seed,active_cells=args.active_cells,packet_bytes=packet_bytes,
                power=power,noise=noise)
            outcomes={}
            for name,policy in [('original_R',original),('trained_R',learned),
                                ('trained_R_SU_cap1',su_cap),('SU_PF_reported',None)]:
                outcomes[name]=existing.evaluate_policy(
                    name=name,actor=policy,seed=seed,active_cells=args.active_cells,
                    packet_bytes=packet_bytes,H=H,report=report,rates=rates,
                    power=power,noise=noise)
                print('R_DIAG_POLICY',i,name,dict(
                    timely_bytes=outcomes[name]['timely_bytes'],
                    delivery_fraction=outcomes[name]['delivery_fraction'],
                    mu_mimo_rbgs=outcomes[name]['mu_mimo_rbgs'],
                    action_fingerprint_sha256=outcomes[name]['action_fingerprint_sha256']),
                    flush=True)
            # Count the physical allocation's MU-RBGs rather than assuming
            # mandatory HARQ retransmissions cannot share an RBG.
            row=dict(index=i,seed=seed,active_cells=args.active_cells,
                packet_bytes=packet_bytes,checkpoint_sha256=hashes,
                sensitivity=sensitivity,policies=outcomes)
        with records.open('a') as fp:
            fp.write(json.dumps(row,sort_keys=True)+'\n');fp.flush();os.fsync(fp.fileno())
        rows.append(row)
        print('R_DIAG_SCENARIO_RECORDED',i,flush=True)
        del H,report,rates
        gc.collect();torch.cuda.empty_cache()
    total={}
    for name in ('original_R','trained_R','trained_R_SU_cap1','SU_PF_reported'):
        offered=sum(r['policies'][name]['offered_bytes'] for r in rows)
        timely=sum(r['policies'][name]['timely_bytes'] for r in rows)
        mu=sum(r['policies'][name]['mu_mimo_rbgs'] for r in rows)
        total[name]=dict(offered_bytes=offered,timely_bytes=timely,
                         delivery_fraction=timely/offered,mu_mimo_rbgs=mu)
    sens=[x for r in rows for x in r['sensitivity']]
    diagnostic=dict(
        active_cells=args.active_cells,scenarios=len(rows),
        first_stage_disagreement=sum(x['stage0_different'] for x in sens),
        complete_trace_differences=sum(x['full_trace_different'] for x in sens),
        available_rbgs=sum(x['available_rbgs'] for x in sens),
        max_first_stage_logit_delta=max(x['max_first_stage_logit_delta'] for x in sens),
        max_first_stage_prob_delta=max(x['max_first_stage_prob_delta'] for x in sens),
        original_stage0_stop=sum(x['stop_at_stage0_original'] for x in sens),
        trained_stage0_stop=sum(x['stop_at_stage0_trained'] for x in sens),
        mean_original_action_logp_delta=sum(
            x['trained_logp_of_original_actions']-x['original_stage_logp']
            for x in sens)/len(sens),
        results=total,checkpoint_sha256=hashes,
        claim_limit='Posthoc SU-cap ablation, not a fair trained-SU or paper PF-Greedy baseline')
    tmp=out/'diagnostic_summary.json.tmp'
    tmp.write_text(json.dumps(diagnostic,sort_keys=True,indent=2)+'\n')
    os.replace(tmp,out/'diagnostic_summary.json')
    assert hashes=={'original':existing.sha(baseline),'trained':existing.sha(trained)}
    print('R_DIAG_ACTION_SENSITIVITY_AND_SU_CAP_COMPLETE',json.dumps(diagnostic,sort_keys=True),flush=True)
    print('R_DIAG_NO_TRAINING_OR_CHECKPOINT_MODIFICATION_PASS',flush=True)


if __name__=='__main__':
    main()
