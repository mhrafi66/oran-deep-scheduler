#!/usr/bin/env python3
"""Stage 4b: analyse a paired closed-loop run (adapt vs frozen). Pairing checks, divergence, timelines, metrics."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_clock import DeploymentClock
D = Path(sys.argv[1]); OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else D / 'pair_analysis.json'
A = json.load(open(D / 'adapt/arm.json')); F = json.load(open(D / 'frozen/arm.json'))
WIN = {0: 'pre_shift', 1: 'post_shift_before_activation', 2: 'post_activation'}
res = dict(manifest=dict(indices=A['indices'], cohort_seeds=A['cohort_seeds'], p_pre=A['p_pre'], p_post=A['p_post'], shift_at=A['shift_at'],
                         source_fingerprint=A['source_fingerprint'], checkpoint=A['checkpoint'], initial_actor_sha=A['initial_actor_sha'],
                         same_initial=A['initial_actor_sha'] == F['initial_actor_sha']), checks={}, windows={}, events=dict(adapt=A['events'], frozen=F['events']))
n = min(len(A['cohorts']), len(F['cohorts']))
first_div = None
for k in range(n):
    ca, cf = A['cohorts'][k], F['cohorts'][k]
    same_dec = ca['decisions'] == cf['decisions']
    exo = (ca['metrics'] and cf['metrics'] and all(ca['metrics']['cells'][c]['offered_by_ue_sha'] == cf['metrics']['cells'][c]['offered_by_ue_sha']
                                                  and ca['metrics']['cells'][c]['offered'] == cf['metrics']['cells'][c]['offered'] for c in ca['metrics']['cells']))
    same_service = ca['metrics'] == cf['metrics']
    same_policy = ca['site_policy_sha'] == cf['site_policy_sha']
    upd_same = (ca.get('update') or {}).get('learner_weights_sha') == (cf.get('update') or {}).get('learner_weights_sha')
    res['checks'][WIN.get(k, k)] = dict(site_policy_identical=same_policy, site_decisions_identical=same_dec, service_identical=same_service,
                                        exogenous_offered_identical_all_21_cells=exo, update_result_identical=upd_same,
                                        site_decisions=len(ca['decisions']))
    if first_div is None and not same_dec:
        for j, (x, y) in enumerate(zip(ca['decisions'], cf['decisions'])):
            if x != y:
                first_div = dict(cohort=k, decision_index=j, tti=j // 3, cell=x[0], global_slot=ca['slot_range'][0] + j // 3); break
res['first_action_divergence'] = first_div


def frac(t, o):
    return None if o == 0 else t / o


for k in range(n):
    w = {}
    for name, arm in (('adapt', A), ('frozen', F)):
        m = arm['cohorts'][k]['metrics']
        if m is None:
            continue
        s = m['site']
        w[name] = dict(site_policy_version=arm['cohorts'][k]['site_version'], arrival_probability=arm['cohorts'][k]['arrival_probability'],
                       site=dict(offered=s['offered'], timely=s['timely'], failed_deadline=s['failed'], timely_fraction=frac(s['timely'], s['offered'])),
                       cells={c: dict(offered=m['cells'][str(c)]['offered'], timely=m['cells'][str(c)]['timely'], failed=m['cells'][str(c)]['failed'],
                                      timely_fraction=frac(m['cells'][str(c)]['timely'], m['cells'][str(c)]['offered'])) for c in (0, 1, 2)},
                       qos={q: dict(offered=s['by_class'][str(q)]['offered'], timely=s['by_class'][str(q)]['timely'],
                                    timely_fraction=frac(s['by_class'][str(q)]['timely'], s['by_class'][str(q)]['offered']),
                                    flag=('NO OFFERED TRAFFIC' if s['by_class'][str(q)]['offered'] == 0 else None)) for q in range(3)},
                       world_21=dict(m['world'], timely_fraction=frac(m['world']['timely'], m['world']['offered'])),
                       update=arm['cohorts'][k].get('update'))
    if 'adapt' in w and 'frozen' in w:
        w['paired_difference_adapt_minus_frozen'] = dict(
            site_timely_bytes=w['adapt']['site']['timely'] - w['frozen']['site']['timely'],
            site_failed_bytes=w['adapt']['site']['failed_deadline'] - w['frozen']['site']['failed_deadline'],
            site_timely_fraction=(None if w['adapt']['site']['timely_fraction'] is None else w['adapt']['site']['timely_fraction'] - w['frozen']['site']['timely_fraction']),
            qos_timely_bytes={q: w['adapt']['qos'][q]['timely'] - w['frozen']['qos'][q]['timely'] for q in range(3)},
            world_21_timely_bytes=w['adapt']['world_21']['timely'] - w['frozen']['world_21']['timely'])
    res['windows'][WIN.get(k, k)] = w
# deployment-cadence timeline over the same physical horizon (measured 19.7 s contended update -> 39,400 slots)
clk = DeploymentClock(batch_slots=16, maturity_slots=0, delay_slots=39_400, pickup_slots=1)
active, ups = clk.run(16 * n)
res['deployment_cadence'] = dict(delay_slots=39_400, horizon_slots=16 * n, activations=len(ups), active_versions=sorted(set(active)),
                                 note='no activation inside the physical horizon: the deployment-cadence adapting arm schedules exactly like the frozen arm here')
res['tti_wall_s'] = {name: [sum(c['tti_wall_s']) for c in arm['cohorts']] for name, arm in (('adapt', A), ('frozen', F))}
OUT.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(dict(checks=res['checks'], first_action_divergence=first_div,
                      primary=(res['windows'].get('post_activation') or {}).get('paired_difference_adapt_minus_frozen')), indent=1, default=str))
