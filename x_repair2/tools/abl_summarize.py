"""Summarize the CPU ablation run: training updates and matched evaluation per arm and replicate; CPU acceptance v2
for the candidate (D) against the reference (A), and the same per-replicate criteria for every arm as candidate."""
import json, math, sys, hashlib, shutil, subprocess
from pathlib import Path
RUN = Path(sys.argv[1]); SRC = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(SRC / 'scripts'), str(SRC / 'src')]
import torch
import scientific_phase4_x as gate
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
SPL = gate.SPLITS; SEEDS = [s for _, ss in SPL for s in ss]
arms = json.loads((RUN / 'arms.json').read_text())
train = {}
for d in sorted((RUN / 'train').iterdir()):
    if not (d / 'results.json').exists():
        continue
    reps = json.loads((d / 'results.json').read_text())['reports']
    acc = [r for r in reps if any(isinstance(a, dict) and a.get('accepted') for a in (r['update'].get('actor') or []))]
    gates = [(r['cohort'], (r['update'].get('x_gate') or {}).get('decision'), (r['update'].get('x_gate') or {}).get('p_value'),
              (r['update'].get('x_gate') or {}).get('mean_pairwise_cosine')) for r in reps
             if (r['update'].get('x_gate') or {}).get('decision') not in (None, 'collecting block')]
    kl = [a.get('world_kl_estimate') for r in reps for a in (r['update'].get('actor') or []) if isinstance(a, dict) and a.get('accepted')]
    mlr = [a.get('max_log_ratio') for r in reps for a in (r['update'].get('actor') or []) if isinstance(a, dict) and a.get('accepted')]
    p = unpack(torch.load(d / 'checkpoint.pt', map_location='cpu', weights_only=True))
    a0, a1 = p['learner']['x_initial'], p['learner']['modules']['actor']
    dl2 = math.sqrt(sum(float((a1[k].double() - a0[k].double()).square().sum()) for k in a1))
    stop_l2 = math.sqrt(sum(float((a1[k].double() - a0[k].double()).square().sum()) for k in a1 if k in
                            ('head.goal_stop', 'head.goal_stop_embedding', 'residual_decoder.stop')))
    train[d.name] = dict(cohorts=len(reps), accepted_actor_updates=len(acc), parameter_change_l2=dl2, stop_parameter_change_l2=stop_l2,
                         block_decisions=gates, max_world_kl=max(kl) if kl else None, max_log_ratio=max(mlr) if mlr else None,
                         training_timely_bytes=[r['timely_bytes'] for r in reps], seconds=sum(r['seconds'] for r in reps))
units = {}
for d in (RUN / 'eval').iterdir():
    for f in d.glob('*.json'):
        u = json.loads(f.read_text()); units[(d.name, u['seed'], u['mode'])] = u
def pct(k):
    m = units[k]['metrics']; return 100. * m['timely_bytes'] / m['offered_bytes']
models = sorted({k[0] for k in units})
table = {}
for m in models:
    row = {}
    for name, ss in SPL:
        for mode in (('PF',) if m == 'PF' else ('greedy', 'sampled')):
            ks = [(m, s, mode) for s in ss]
            if all(k in units for k in ks):
                row[f'{name}-{mode}'] = sum(pct(k) for k in ks) / len(ss)
                if m not in ('PF', 'initial') and all(('initial', s, mode) in units for s in ss):
                    row[f'{name}-{mode}-gain'] = sum(pct(k) - pct(('initial', s, mode)) for k, s in zip(ks, ss)) / len(ss)
    row['stop_greedy'] = {s: units[(m, s, 'greedy')].get('stop') for s in SEEDS if (m, s, 'greedy') in units}
    row['assign_greedy'] = {s: units[(m, s, 'greedy')]['metrics']['scheduled_user_rbg_assignments'] for s in SEEDS if (m, s, 'greedy') in units}
    row['ack_nack_greedy'] = {s: (units[(m, s, 'greedy')].get('phy', {}).get('ack'), units[(m, s, 'greedy')].get('phy', {}).get('nack')) for s in SEEDS if (m, s, 'greedy') in units}
    table[m] = row
agg = {}
for arm in arms:
    reps = [m for m in models if m.startswith(arm + '_b')]
    agg[arm] = {}
    for key in [f'{n}-{mo}-gain' for n, _ in SPL for mo in ('greedy', 'sampled')]:
        agg[arm][key] = gate.interval([table[m][key] for m in reps if key in table[m]])
# acceptance v2: candidate D vs reference A
def acceptance(cand, ref, name):
    A = OUT / f'acceptance_{name}'
    if A.exists(): shutil.rmtree(A)
    (A / 'units').mkdir(parents=True)
    for d in ('initial', 'PF'):
        shutil.copytree(RUN / 'eval' / d, A / 'units' / d)
    reps = sorted(m.split('_b')[1] for m in models if m.startswith(cand + '_b'))
    for r in reps:
        shutil.copytree(RUN / 'eval' / f'{cand}_b{r}', A / 'units' / f'candidate_b{r}')
        shutil.copytree(RUN / 'eval' / f'{ref}_b{r}', A / 'units' / f'reference_b{r}')
    for f in (A / 'units').rglob('*.trace.jsonl.gz'): f.unlink()
    subprocess.run([sys.executable, str(SRC / 'chpc_x' / 'make_bindings.py'), '--train-root', str(RUN / 'train'), '--replicates',
                    *[f'b{r}' for r in reps], '--candidate-prefix', f'{cand}_', '--reference-prefix', f'{ref}_', '--candidate-source', str(SRC),
                    '--reference-source', str(SRC), '--resume', str(RUN / 'resume' / 'resume_check.json'), '--device', 'cpu',
                    '--out', str(A / 'bindings.json')], check=True, capture_output=True)
    rc = subprocess.run([sys.executable, str(SRC / 'scripts' / 'scientific_phase4_x.py'), '--root', str(A), '--device', 'cpu'],
                        capture_output=True, text=True).returncode
    acc = json.loads((A / 'ACCEPTANCE.json').read_text())
    return dict(exit=rc, verdict=acc['verdict'], classification=acc['classification'], checks=acc['checks'],
                replicates={r: dict(verdict=v['verdict'], checks=v['checks'], gains=v['gains'], accepted=v['accepted_actor_updates'])
                            for r, v in acc['replicate_results'].items()}, aggregate=acc['aggregate'])
accs = {}
for arm in arms:
    if arm != 'A' and any(m.startswith(arm + '_b') for m in models):
        try:
            accs[arm] = acceptance(arm, 'A', arm)
        except Exception as exc:
            accs[arm] = dict(error=str(exc))
json.dump(dict(train=train, eval=table, aggregate=agg, acceptance=accs), open(OUT / 'ablations_cpu.json', 'w'), indent=1, default=str)
for arm, a in accs.items():
    print(arm, a.get('exit'), a.get('verdict'), a.get('classification'), {r: v['verdict'] for r, v in a.get('replicates', {}).items()})
for m in models:
    print(f"{m:10s}", ' '.join(f"{k}={v:+.2f}" if 'gain' in k else f"{k}={v:.2f}" for k, v in table[m].items() if isinstance(v, float)))
