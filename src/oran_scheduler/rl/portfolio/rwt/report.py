"""Conservative report: mechanics and learning claims have distinct evidence."""
import json
from ..campaign_contract import atomic_json


def write_report(pilot,output,checkpoint):
    rows=pilot.rows;steps=[s for r in rows for s in r['update'].get('actor',[])]
    summary=dict(architecture=pilot.config['architecture'],completed_cohorts=pilot.curriculum.next_cohort,
        source_sha256=pilot.contract['source_sha256'],checkpoint=str(checkpoint.resolve()),
        main_training_physical_ttis=pilot.learner.world_ttis,teacher_physical_ttis=pilot.teacher_ttis,
        accepted_actor_steps=sum(s.get('accepted',False) for s in steps),
        rejected_actor_steps=sum(not s.get('accepted',False) for s in steps),
        fixed_history_greedy_changes=sum(r['fixed_history_greedy_decisions_changed'] for r in rows),
        generalization_verdict='not established by this engineering pilot')
    evaluation=output/'evaluation/summary.json'
    text=[f"# {pilot.config['architecture']} {'extended campaign' if pilot.config['schema']=='rwt-pf-temporal-scale-v1' else 'bounded pilot'}",'',f"Source: `{summary['source_sha256']}`",'',
          f"Committed cohorts: {summary['completed_cohorts']}; main physical TTIs: {summary['main_training_physical_ttis']}; extra teacher TTIs: {summary['teacher_physical_ttis']}.",
          f"Native actor steps: {summary['accepted_actor_steps']} accepted, {summary['rejected_actor_steps']} rejected.",
          f"Fixed-history native greedy choices changed: {summary['fixed_history_greedy_changes']}.",'',
          'These are training-mechanics observations. Parameter changes, losses and nonzero service do not prove learning.']
    if evaluation.exists():
        ev=json.loads(evaluation.read_text());summary['evaluation_physical_ttis']=ev['evaluation_physical_ttis']
        text+=['','| Seed | Policy | Timely / offered original bytes |','|---|---|---|']
        for r in ev['rows']:text.append(f"| {r['seed']} | {r['label']} | {r['timely_bytes']} / {r['offered_bytes']} |")
    else:text+=['','Matched held-out evaluation pending; run the supplied evaluation command.']
    text+=['',f"Generalization and constraint feasibility remain unestablished. Prices are frozen at 0.1; configured main training TTIs: {pilot.protocol.total*pilot.config['cohorts']} (at most 16,384). No dual learning is implemented in this RWT campaign.",
           'Teacher value warmstart, when enabled, estimates PF continuation before fresh actor adaptation. Combined D1+D2 effects need the separate ablation configs for attribution.',
           'The PHY and its report-versus-realized SINR limitation are unchanged; per-grant measurements are in the JSON evidence.']
    atomic_json(output/'results.json',summary);(output/'morning_report.md').write_text('\n'.join(text)+'\n')
