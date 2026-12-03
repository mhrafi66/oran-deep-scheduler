"""Fail-closed learning/provenance checks; no Torch dependency.

Passing is a necessary bounded-pilot condition, never proof of RL correctness
or full-scale permission. Rejected/no-op updates cannot satisfy these checks.
"""
import math


def training_seed_set(config, completed_cohorts):
    seed=config['seed']
    used={seed}
    for i in range(completed_cohorts):
        used.add(seed+1009*i)
        # Conservatively reserve all evaluation seeds, including unused blocks.
        used.update(seed+500000+i*1009+j*103 for j in range(4))
    return used


def assert_held_out(seeds,config,completed_cohorts):
    if not seeds or len(seeds)!=len(set(seeds)):
        raise ValueError('Held-out evaluation seeds must be nonempty and unique')
    overlap=set(seeds)&training_seed_set(config,completed_cohorts)
    if overlap:raise ValueError(f'Evaluation overlaps training/dual seed plan: {sorted(overlap)}')


def validate_learning_evidence(result):
    if result.get('schema')!='phase4-integrated-v2':raise ValueError('Unknown result schema')
    arch=result['config']['architecture'];rows=result['reports']
    if arch=='P' and not result['config'].get('calibration_sha256'):raise ValueError('P requires held-out calibration')
    successful=[]
    for row in rows:
        update=row['update'];steps=update.get('actor',[])
        accepted=[s for s in steps if s.get('accepted') is True and
                  s.get('changed_parameter_tensors',s.get('actor_changed_tensors',0))>0]
        if not accepted:continue
        if arch=='S':
            ok=(update.get('q_parameter_tensors_changed',0)>0 and math.isfinite(update.get('q_loss',float('nan')))
                and update.get('genuine_policy_atoms',0)>0
                and any(0 < s.get('gradient_norm',0) < math.inf
                        and 0 < s.get('policy_loss',0) < math.inf for s in accepted))
        else:
            critic=update.get('critic',[])
            if isinstance(critic,dict):critic=[critic]
            ok=any(c.get('changed_parameter_tensors',0)>0 and math.isfinite(c.get('loss',float('nan')))
                   and c.get('gradient_norm',0)>0 for c in critic)
            ok=ok and math.isfinite(update.get('frozen_value_absmax',float('nan'))) and update['frozen_value_absmax']>0
        if arch=='P':
            ok=ok and update.get('particles')==128 and len(update.get('finalist_indices',[]))==8
            ok=ok and bool(update.get('scenario_decision_ttis')) and not (set(update.get('search_seeds',[]))&set(update.get('validation_seeds',[])))
        if arch=='T':
            ok=ok and update.get('genuine_subset_decisions',0)>0
            if 'temporal' in result['config']:
                ok=ok and any(s.get('selector_policy_grad_norm',0)>0 and s.get('selector_head_changed')
                              for s in accepted) and row.get('omitted_with_demand',0)>0
                ok=ok and row.get('max_eligible',0)>10 and any(x['offered']>0 for x in row.get('omitted_originals',[]))
        if ok:successful.append(row)
    if len({r['cohort'] for r in successful})<2 or len({r['seed'] for r in successful})<2:
        suffix='; T additionally requires >10 eligible UEs and stochastic selector updates' if arch=='T' else ''
        raise ValueError('Need accepted native actor and trained value/Q updates in at least two fresh cohorts'+suffix)
    return dict(architecture=arch,accepted_fresh_cohorts=len(successful),
                qualification='Necessary bounded learning checks only; no convergence or full-scale authorization')
