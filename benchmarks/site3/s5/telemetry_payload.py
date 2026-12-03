#!/usr/bin/env python3
"""Stage 5 (measurement): minimal site telemetry payload for an X-C update, its measured size, and sufficiency proof.

Payload per site batch (only what the X-C learner reads; everything else is dropped):
  per decision (cell, slot): actor observation tensors (RObservation), X public aux (raw_prefix_bytes, nominal_bytes),
      recorded actions (goal[4], bundle[4], residual[8,18]), the trainer's integrity-check fields (proposals, goal masks,
      legal masks, genuine components, allocation, candidate ids), behaviour log-probs old_components[16], genuine[16],
      policy/dual version, forced-retry ids
  per slot: the site's own reward/cost feedback rows [3,44] and per-UE timely/expired rows [3,2,40] (mature at close)
  per batch: the site's dual-price rows [3,43], behaviour policy version, cohort id, initialization feedback rows [3,44]
Dropped as simulator-only / not read by X-C: full_public (40-UE public causal tensors), 21-cell public frames, remote
cells' feedback rows and decisions, trace log-prob copies/categorical logits/decision bookkeeping.
Reconstruction pads remote rows with zeros (Stage 3f boundary test: the site update is invariant to remote rows).
"""
import argparse, copy, copyreg, hashlib, io, json, os, sys, time, types
from dataclasses import fields, replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
for p in (X / 'scripts', X / 'src', X): sys.path.insert(0, str(p))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
SITE = (0, 1, 2)
OBS_TENSORS = ('ue', 'packet', 'packet_valid', 'history', 'history_valid', 'edge', 'edge_valid', 'pair', 'rbg', 'global_features', 'ue_valid', 'eligible', 'ranks')
OBS_META = ('candidate_ids', 'tti_index', 'report_tti', 'radio_source_id')


def nbytes(obj):
    b = io.BytesIO(); torch.save(obj, b); return b.tell()


def to_payload(traj, duals, *, cohort_index, behaviour_version):
    slots = []
    for r in traj.records:
        dec = {}
        for c, s in sorted(r.actors.items()):
            if c not in SITE:
                continue
            t = s.native_trace
            dec[c] = dict(
                obs={k: getattr(s.observation, k).clone() for k in OBS_TENSORS} | {k: getattr(s.observation, k) for k in OBS_META},
                aux=dict(raw_prefix_bytes=s.x_aux.raw_prefix_bytes.clone(), nominal_bytes=s.x_aux.nominal_bytes.clone(), source=s.x_aux.source),
                act=dict(goal=t.goal_actions.clone(), bundle=t.bundle_actions.clone(), residual=t.actions.clone()),
                check=dict(proposals=t.proposals, goal_masks=t.goal_masks.clone(), legal_masks=t.legal_masks.clone(), genuine_components=t.genuine_components.clone(),
                           allocation=t.allocation.candidate_by_user_slot.clone(), queue_ids=t.decision.queue_ue_by_candidate),
                old_components=s.old_components.clone(), genuine=s.genuine.clone(), dual_version=s.dual_version, forced_retry_ues=s.forced_retry_ues)
        slots.append(dict(tti=r.tti_index, terminated=r.terminated, feedback=r.feedback[:3].clone(), ue_feedback=r.ue_feedback[:3].clone(), decisions=dec))
    init = getattr(traj, 'initialization_feedback', None)
    return dict(version=1, cohort_index=cohort_index, behaviour_version=behaviour_version, duals=duals[:3].detach().cpu().clone(),
                initialization_feedback=(init[:3].clone() if init is not None else None), slots=slots)


def from_payload(p, template_traj, *, n_cells=21):
    """Rebuild a PortfolioPhysicalTrajectory carrying ONLY payload content (remote rows zero, simulator-only fields absent)."""
    from oran_scheduler.rl.phase6_r_actor import RObservation
    from oran_scheduler.rl.portfolio.x_actor import XPublicAux, XFullTrace
    from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioRecordedDecision, PortfolioPhysicalTTIRecord
    from oran_scheduler.schedulers.allocation import CellAllocation
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    recs = []
    for sl in p['slots']:
        actors = {}
        for c, d in d_items(sl['decisions']):
            obs = RObservation(**d['obs'])
            aux = XPublicAux(**d['aux'])
            ch = d['check']; z = torch.zeros(())
            alloc = CellAllocation(ch['allocation'])
            trace = XFullTrace(logp=z, entropy=z, allocation=alloc, decision=DownlinkSchedulingDecision(alloc, ch['queue_ids'], None),
                               actions=d['act']['residual'], legal_masks=ch['legal_masks'], component_logps=torch.zeros(16),
                               goal_actions=d['act']['goal'], bundle_actions=d['act']['bundle'], goal_masks=ch['goal_masks'],
                               proposals=ch['proposals'], genuine_components=ch['genuine_components'], component_entropies=torch.zeros(16))
            actors[c] = PortfolioRecordedDecision(architecture='X', observation=obs, full_public=None, native_trace=trace, x_aux=aux,
                                                  forced_retry_ues=d['forced_retry_ues'], old_logp=z, old_components=d['old_components'],
                                                  genuine=d['genuine'], dual_version=d['dual_version'])
        fb = torch.zeros(n_cells, sl['feedback'].shape[1], dtype=sl['feedback'].dtype); fb[:3] = sl['feedback']
        ufb = torch.zeros(n_cells, *sl['ue_feedback'].shape[1:], dtype=sl['ue_feedback'].dtype); ufb[:3] = sl['ue_feedback']
        recs.append(PortfolioPhysicalTTIRecord(tti_index=sl['tti'], feedback=fb, actors=types.MappingProxyType(actors), terminated=sl['terminated'], ue_feedback=ufb))
    out = replace(template_traj, records=tuple(recs))
    if p['initialization_feedback'] is not None:
        f0 = torch.zeros_like(template_traj.initialization_feedback); f0[:3] = p['initialization_feedback']
        out = replace(out, initialization_feedback=f0)
    duals = torch.zeros(n_cells, p['duals'].shape[1], dtype=p['duals'].dtype); duals[:3] = p['duals']
    return out, duals


def d_items(d):
    return sorted(d.items())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fixtures', nargs='+', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    files = []
    for fx in a.fixtures:
        fx = Path(fx); meta = json.loads((fx / 'capture_meta.json').read_text())
        files += [(fx / f'cohort{k}_trajectory.pt', c['index']) for k, c in enumerate(meta['cohorts'])]
    res = dict(cohorts={}, notes=[])
    for path, idx in files[:4]:
        d = torch.load(path, map_location='cpu', weights_only=False); tr = d['trajectory']
        site = replace(tr, records=tuple(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}) for r in tr.records))
        p = to_payload(site, d['duals'], cohort_index=idx, behaviour_version=0)
        dec = [dd for sl in p['slots'] for dd in sl['decisions'].values()]
        s0 = dec[0]
        comp = dict(per_decision_obs=nbytes(s0['obs']), per_decision_aux=nbytes(s0['aux']), per_decision_actions=nbytes(s0['act']),
                    per_decision_checks=nbytes(s0['check']), per_decision_behaviour=nbytes(dict(o=s0['old_components'], g=s0['genuine'], v=s0['dual_version'], f=s0['forced_retry_ues'])),
                    per_slot_feedback=nbytes(dict(f=p['slots'][0]['feedback'], u=p['slots'][0]['ue_feedback'])),
                    per_batch_meta=nbytes(dict(duals=p['duals'], init=p['initialization_feedback'], v=p['behaviour_version'], c=p['cohort_index'])))
        # saved-fixture comparison (what the capture stores per site batch)
        full_site = nbytes(site.records); full_cohort_file = path.stat().st_size
        sim_only = dict(full_public_per_decision=nbytes(next(iter(site.records[3].actors.values())).full_public),
                        frames_21cell_per_batch=nbytes(d['frames']), remote_rows_per_slot=nbytes(dict(f=tr.records[3].feedback[3:], u=tr.records[3].ue_feedback[3:])),
                        trace_extras_per_decision=nbytes(dict(cl=getattr(next(iter(site.records[3].actors.values())).native_trace, 'categorical_logits', None),
                                                              lp=next(iter(site.records[3].actors.values())).native_trace.component_logps)))
        busy = sum(1 for sl in p['slots'] for dd in sl['decisions'].values() if bool((dd['check']['allocation'] >= 0).any()))
        res['cohorts'][idx] = dict(slots=len(p['slots']), decisions=len(dec), busy_decisions=busy, payload_bytes=nbytes(p), components=comp,
                                   saved_site_records_bytes=full_site, saved_cohort_file_bytes=full_cohort_file, simulator_only=sim_only,
                                   report_ttis=sorted({dd['obs']['report_tti'] for sl in p['slots'] for dd in sl['decisions'].values()}))
        torch.save(p, Path(a.out) / f'payload_cohort{idx}.pt')
        print(idx, json.dumps(res['cohorts'][idx]), flush=True)
    b64 = [torch.load(Path(a.out) / f'payload_cohort{idx}.pt', weights_only=False) for _, idx in files[:4]]
    res['batch64_payload_bytes'] = nbytes(b64)
    json.dump(res, open(Path(a.out) / 'payload_sizes.json', 'w'), indent=1, default=str)
    print('64-slot batch bytes', res['batch64_payload_bytes'])
