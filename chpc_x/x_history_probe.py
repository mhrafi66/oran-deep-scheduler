#!/usr/bin/env python3
"""Locate the first greedy STOP crossing in a sequence of saved X actor states (read-only on the inputs).

Inputs: --steps FILE... in training order (each a torch file holding an actor state dict, a {'actor': ...} dict, or a
phase4 checkpoint whose learner.modules.actor / learner.x_initial are used), and --panel-from (which state builds the
fixed panel: its greedy rollout on --seed). For every step and every panel state this records the native greedy
construction: goal STOP margins and choices, residual STOP margins and choices, UE-RBG assignments. Reported:
  * per step: assignments, states with service, goal/residual STOP counts, mean margins;
  * the first step at which each state loses service, attributed to goal-level STOP (a chosen goal replaced by STOP)
    and/or residual-band STOP (a residual UE replaced by STOP), and the first step with zero panel service.
Works on CPU or CUDA; for the historical CUDA job use --device cuda:0 so the panel's public inputs are the device ones."""
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def actor_state(obj, which='actor'):
    if isinstance(obj, dict) and 'learner' in obj:
        obj = obj['learner']
    if isinstance(obj, dict) and 'modules' in obj:
        return obj['x_initial'] if which == 'initial' else obj['modules']['actor']
    if isinstance(obj, dict) and 'actor' in obj and isinstance(obj['actor'], dict):
        return obj['actor']
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', type=Path, default=HERE.parent); ap.add_argument('--config', default='temporal/X.json')
    ap.add_argument('--steps', type=Path, nargs='+', required=True)
    ap.add_argument('--initial-from', type=Path, help='checkpoint whose learner.x_initial is step 0 (prepended)')
    ap.add_argument('--seed', type=int, default=22490017); ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); root = a.source.resolve()
    for p in (HERE, root / 'scripts', root / 'src', root):
        sys.path.insert(0, str(p))
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4'))); torch.use_deterministic_algorithms(True)
    from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
    from oran_scheduler.utils.repro_trace import digest
    from run_phase4_portfolio_world_smoke import ACTORS
    from x_panel import probe, summarize, build_panel
    import hashlib
    states, names = [], []
    if a.initial_from:
        states.append(actor_state(torch.load(a.initial_from, map_location='cpu', weights_only=False), 'initial'))
        names.append(f'{a.initial_from}:x_initial')
    for f in a.steps:
        states.append(actor_state(torch.load(f, map_location='cpu', weights_only=False))); names.append(str(f))
    def actor(state):
        m = ACTORS['X']().to(a.device); m.load_state_dict({k: v.to(a.device) for k, v in state.items()}, strict=True)
        return m.eval()
    with torch.no_grad():
        panel, keys, row = build_panel(root, actor(states[0]), seed=a.seed, device=a.device, config=a.config)
        rows = []
        for name, state in zip(names, states):
            res = probe(actor(state), panel)
            rows.append(dict(step=name, actor_sha256=digest(state), summary=summarize(res),
                             per_state=[dict(state=keys[s['state']], assignments=s['assignments'], goal_actions=s['goal_actions'],
                                             goal_stop=[d['stop'] for d in s['decisions'] if d['kind'] == 'goal'],
                                             residual_stop=sum(d['stop'] for d in s['decisions'] if d['kind'] == 'residual'),
                                             residual_genuine=sum(d['kind'] == 'residual' for d in s['decisions']))
                                        for s in res]))
    first = []
    for i in range(len(keys)):
        base = rows[0]['per_state'][i]
        if base['assignments'] == 0:
            continue
        for k in range(1, len(rows)):
            cur, prev = rows[k]['per_state'][i], rows[k - 1]['per_state'][i]
            if cur['assignments'] == 0:
                goal_cause = any(g != 0 for g in prev['goal_actions']) and all(g == 0 for g in cur['goal_actions'])
                residual_cause = cur['residual_stop'] > prev['residual_stop'] or (prev['residual_genuine'] > 0 and cur['residual_genuine'] == 0)
                first.append(dict(state=keys[i], first_empty_step=k, step_name=rows[k]['step'], goal_level=goal_cause,
                                  residual_level=residual_cause, assignments_before=prev['assignments']))
                break
    zero = next((r['step'] for r in rows if r['summary']['assignments'] == 0), None)
    report = dict(schema='x-history-probe-v1', source_sha256=source_fingerprint(root), device=a.device, seed=a.seed,
                  inputs={n: hashlib.sha256(Path(n.split(':x_initial')[0]).read_bytes()).hexdigest() for n in names},
                  panel_row=row, steps=[dict(step=r['step'], actor_sha256=r['actor_sha256'], **r['summary']) for r in rows],
                  first_service_loss_per_state=first, first_zero_service_step=zero, per_state=rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=str))
    for r in report['steps']:
        print(r['step'], r['assignments'], r['goal'].get('stop'), r['residual'].get('stop'),
              round(r['residual'].get('mean_margin', 0), 5), round(r['goal'].get('mean_margin', 0), 5))
    print('first zero-service step:', zero)


if __name__ == '__main__':
    main()
