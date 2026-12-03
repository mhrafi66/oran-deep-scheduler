"""Evaluate every model of the ablation run on one seed in ONE process (shared deterministic CIR memo), writing
x_eval_unit.py units (provenance-bound, same format as the GPU workflow). Usage: abl_eval.py SRC RUN SEED [MODELS...]
MODELS default: all train/<model>/checkpoint.pt plus initial (from the first candidate run) and PF."""
import sys, runpy, json
from pathlib import Path
src, run, seed = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
for p in (src + '/scripts', src + '/src', src):
    sys.path.insert(0, p)
sys.path.insert(0, '/home/claude/x2/scratch')
import cirmemo
cirmemo.install()
# x_eval_unit inserts its own paths on every run; the checkpoint runtime contract hashes importlib distributions over
# sys.path (duplicates included), so each run must start from the same path list as the training launcher.
SAVED_PATH = list(sys.path)
CFG = json.loads((run / 'arms.json').read_text())          # {train_dir_prefix: config}
ev = src + '/scripts/x_eval_unit.py'
jobs = []
first_cand = sorted((run / 'train').glob('D_b*'))[0]
jobs.append(('PF', None, None, 'PF', 'PF'))
for mode in ('greedy', 'sampled'):
    jobs.append(('initial', first_cand / 'checkpoint.pt', CFG['D'], 'initial', mode))
    for d in sorted((run / 'train').iterdir()):
        arm = d.name.split('_b')[0]
        done = (d / 'results.json').exists() and json.loads((d / 'results.json').read_text()).get('next_cohort') == int(__import__('os').environ.get('COHORTS', '18'))
        if (d / 'checkpoint.pt').exists() and arm in CFG and done:
            jobs.append((d.name, d / 'checkpoint.pt', CFG[arm], 'trained', mode))
for name, ck, cfg, weights, mode in jobs:
    out = run / 'eval' / name / f'{seed}-{mode}.json'
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [ev, '--source', src, '--weights', weights, '--seed', seed, '--device', 'cpu', '--out', str(out)]
    if weights != 'PF':
        argv += ['--config', cfg, '--checkpoint', str(ck), '--mode', mode]
    sys.argv = argv
    sys.path[:] = SAVED_PATH
    runpy.run_path(ev, run_name='__main__')
