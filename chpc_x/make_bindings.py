#!/usr/bin/env python3
"""Write bindings.json (v2) for scripts/scientific_phase4_x.py from the training runs. No evaluation result is read.

Every DECLARED replicate is listed, also when its run is missing or unreadable: the acceptance gate then fails closed on
the missing evidence instead of judging a smaller sample.

    make_bindings.py --train-root RUN/train --replicates b0 b1 b2 --candidate-prefix cand_ --reference-prefix ref_ \
        --candidate-source SRC --reference-source REF --resume RUN/resume/resume_check.json --device cuda:0 --out FILE
"""
import argparse, hashlib, json, math, sys
from pathlib import Path

MU_PF = dict(available=False, reason='no MU-PF scheduler exists on the temporal X simulator path; only the reported-CSI '
                                     'SU-PF baseline (scheduler arch PF in temporal_collection.policy_step) is evaluated')


def accepted_updates(reports):
    """Cohorts whose update applied an accepted actor step (native PPO epoch or a pooled gated update)."""
    n = 0
    for r in reports:
        actor = (r.get('update') or {}).get('actor') or []
        if isinstance(actor, list) and any(isinstance(x, dict) and x.get('accepted') for x in actor):
            n += 1
    return n


def run_entry(run, digest, unpack, torch):
    p = run / 'checkpoint.pt'
    entry = dict(run=str(run))
    try:
        payload = unpack(torch.load(p, map_location='cpu', weights_only=True))
        initial, actor = payload['learner']['x_initial'], payload['learner']['modules']['actor']
        entry.update(checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), weights_sha256=digest(actor),
                     initial_weights_sha256=digest(initial), cohorts=payload['next_cohort'],
                     actor_parameter_change_l2=math.sqrt(sum(float((actor[k].double() - initial[k].double()).square().sum())
                                                             for k in actor)))
    except Exception as exc:  # recorded, never silently skipped
        entry['error'] = f'checkpoint: {type(exc).__name__}: {exc}'
    try:
        reports = json.loads((run / 'results.json').read_text())['reports']
        entry['accepted_actor_updates'] = accepted_updates(reports)
        entry['results_cohorts'] = len(reports)
    except Exception as exc:
        entry['error'] = (entry.get('error', '') + f' results: {type(exc).__name__}: {exc}').strip()
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-root', type=Path, required=True)
    ap.add_argument('--replicates', nargs='+', required=True)
    ap.add_argument('--candidate-prefix', default='cand_'); ap.add_argument('--reference-prefix', default='ref_')
    ap.add_argument('--candidate-source', type=Path, required=True); ap.add_argument('--reference-source', type=Path, required=True)
    ap.add_argument('--resume', type=Path); ap.add_argument('--device', required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.candidate_source / 'src'))
    import torch
    from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
    from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
    from oran_scheduler.utils.repro_trace import digest
    cand = {r: run_entry(a.train_root / f'{a.candidate_prefix}{r}', digest, unpack, torch) for r in a.replicates}
    ref = {r: run_entry(a.train_root / f'{a.reference_prefix}{r}', digest, unpack, torch) for r in a.replicates}
    initial = sorted({e.get('initial_weights_sha256') for e in cand.values() if e.get('initial_weights_sha256')})
    resume = {}
    if a.resume and a.resume.exists():
        try:
            resume = json.loads(a.resume.read_text())
        except ValueError:
            resume = {}
    b = dict(schema='x-acceptance-bindings-v2', replicates=list(a.replicates), device=a.device,
             candidate_source=source_fingerprint(a.candidate_source), reference_source=source_fingerprint(a.reference_source),
             initial_weights_sha256=initial[0] if len(initial) == 1 else None, initial_weights_conflict=len(initial) > 1,
             candidate=cand, reference=ref,
             resume_check=dict(exact=resume.get('exact') is True, accepted_actor_updates=resume.get('accepted_actor_updates'),
                               accepted_after_resume_point=resume.get('accepted_after_resume_point'),
                               file=str(a.resume) if a.resume else None, config=resume.get('config'),
                               cohorts=resume.get('cohorts'), interrupt_after=resume.get('interrupt_after')),
             baselines={'SU-PF': 'reported-CSI SU-PF (x_eval_unit --weights PF)', 'MU-PF': MU_PF})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(b, indent=1))
    print(json.dumps(dict(replicates=b['replicates'], initial=b['initial_weights_sha256'],
                          candidate={r: {k: e.get(k) for k in ('accepted_actor_updates', 'actor_parameter_change_l2', 'error')} for r, e in cand.items()},
                          resume=b['resume_check']), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
