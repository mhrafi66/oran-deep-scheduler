#!/usr/bin/env python3
"""Stage 4b long run analysis (harness s4b-v2): per-cohort pairing, divergence, outcome differences, pooled post-activation."""
import json, sys
from pathlib import Path
D = Path(sys.argv[1]); OUT = D / 'long_analysis.json'
A = json.load(open(D / 'adapt/arm.json')); F = json.load(open(D / 'frozen/arm.json'))
name = lambda k: 'pre_shift' if k == 0 else ('post_shift_before_activation' if k == 1 else f'post_activation_{k - 1}')
n = min(len(A['cohorts']), len(F['cohorts']))
res = dict(label='one development seed, accelerated adaptation', harness=A.get('harness_version'), indices=A['indices'][:n], cohorts_completed_matched=n,
           same_initial=A['initial_actor_sha'] == F['initial_actor_sha'], per_cohort={}, events=dict(adapt=A['events'], frozen=F['events']))
first_div = None
post = dict(adapt=dict(offered=0, timely=0, by_class={q: [0, 0] for q in range(3)}), frozen=dict(offered=0, timely=0, by_class={q: [0, 0] for q in range(3)}))
for k in range(n):
    ca, cf = A['cohorts'][k], F['cohorts'][k]
    ndiff = sum(x != y for x, y in zip(ca['decisions'], cf['decisions']))
    if first_div is None and ndiff:
        j = next(i for i, (x, y) in enumerate(zip(ca['decisions'], cf['decisions'])) if x != y)
        first_div = dict(cohort=k, tti=j // 3, cell=ca['decisions'][j][0], global_slot=ca['slot_range'][0] + j // 3)
    ue_tti_diff = None
    if ca.get('site_ue_feedback') and cf.get('site_ue_feedback'):
        ue_tti_diff = [t for t, (x, y) in enumerate(zip(ca['site_ue_feedback_sha_by_tti'], cf['site_ue_feedback_sha_by_tti'])) if x != y]
    ma, mf = ca['metrics'], cf['metrics']
    exo = all(ma['cells'][c]['offered_by_ue_sha'] == mf['cells'][c]['offered_by_ue_sha'] for c in ma['cells'])
    led = {arm: {c: m['cells'][str(c)].get('ledger', {}) for c in (0, 1, 2)} for arm, m in (('adapt', ma), ('frozen', mf))}
    row = dict(window=name(k), arrival_probability=ca['arrival_probability'],
               site_policy=dict(adapt=ca['site_policy_sha'][:12], frozen=cf['site_policy_sha'][:12]), site_version=dict(adapt=ca['site_version'], frozen=cf['site_version']),
               update=dict(adapt=(ca.get('update') or {}), frozen=(cf.get('update') or {})),
               site_decisions=len(ca['decisions']), differing_site_decisions=ndiff,
               ttis_with_different_site_ack_or_expiry=ue_tti_diff,
               csi_report_digests_identical=ca.get('csi_digests') == cf.get('csi_digests'), exogenous_offered_identical=exo,
               ledger_matches_closed_cohort={arm: all(v.get('matches_closed_cohort') for v in led[arm].values()) for arm in led},
               ledger_overflow_bytes={arm: sum(v.get('overflow', 0) for v in led[arm].values()) for arm in led},
               ledger_unresolved_bytes={arm: sum(v.get('unresolved', 0) for v in led[arm].values()) for arm in led},
               site={arm: dict(offered=m['site']['offered'], timely=m['site']['timely'], expired=m['site']['failed'],
                               timely_pct=100 * m['site']['timely'] / m['site']['offered'],
                               qos={q: dict(offered=m['site']['by_class'][str(q)]['offered'], timely=m['site']['by_class'][str(q)]['timely'],
                                            flag=('NO OFFERED TRAFFIC' if m['site']['by_class'][str(q)]['offered'] == 0 else None)) for q in range(3)},
                               cells={c: (m['cells'][str(c)]['offered'], m['cells'][str(c)]['timely']) for c in (0, 1, 2)})
                     for arm, m in (('adapt', ma), ('frozen', mf))},
               gpu_minutes=dict(adapt=sum(ca['tti_wall_s']) / 60, frozen=sum(cf['tti_wall_s']) / 60))
    row['paired_diff'] = dict(timely_bytes=row['site']['adapt']['timely'] - row['site']['frozen']['timely'],
                              timely_pp=row['site']['adapt']['timely_pct'] - row['site']['frozen']['timely_pct'])
    res['per_cohort'][name(k)] = row
    if k >= 2:
        for arm, m in (('adapt', ma), ('frozen', mf)):
            post[arm]['offered'] += m['site']['offered']; post[arm]['timely'] += m['site']['timely']
            for q in range(3):
                post[arm]['by_class'][q][0] += m['site']['by_class'][str(q)]['offered']; post[arm]['by_class'][q][1] += m['site']['by_class'][str(q)]['timely']
res['first_action_divergence'] = first_div
if n > 2:
    pa, pf = post['adapt'], post['frozen']
    res['primary_pooled_post_activation'] = dict(
        adapt=dict(offered=pa['offered'], timely=pa['timely'], timely_pct=100 * pa['timely'] / pa['offered']),
        frozen=dict(offered=pf['offered'], timely=pf['timely'], timely_pct=100 * pf['timely'] / pf['offered']),
        diff_bytes=pa['timely'] - pf['timely'], diff_pp=100 * pa['timely'] / pa['offered'] - 100 * pf['timely'] / pf['offered'],
        qos={q: dict(offered=pa['by_class'][q][0], adapt_timely=pa['by_class'][q][1], frozen_timely=pf['by_class'][q][1]) for q in range(3)})
OUT.write_text(json.dumps(res, indent=1, default=str))
summary = {k: dict(diff=v['differing_site_decisions'], ue_tti_diff=v['ttis_with_different_site_ack_or_expiry'], csi=v['csi_report_digests_identical'], exo=v['exogenous_offered_identical'],
                   ledger=v['ledger_matches_closed_cohort'], overflow=v['ledger_overflow_bytes'], ver=v['site_version'], paired=v['paired_diff'],
                   upd={a: (v['update'][a].get('accepted'), v['update'][a].get('error', '')[:40] if v['update'][a].get('error') else None) for a in ('adapt', 'frozen')})
           for k, v in res['per_cohort'].items()}
print(json.dumps(dict(summary=summary, first_div=first_div, primary=res.get('primary_pooled_post_activation')), indent=1, default=str))
