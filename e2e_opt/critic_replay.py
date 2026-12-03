#!/usr/bin/env python3
"""Offline replay of captured REAL R/T critic workloads: reference vs reference (independent copies) vs fast modes.

For each captured fit_prefix_values call: identical critic + Adam state and RNG -> run implementation -> compare
per-epoch reports (loss, grad norm), gradients BEFORE clipping (every epoch), Adam moments/steps, updated weights.
For each captured freeze_prefix_batch call: compare initial values, targets, every advantage, the advantage scale;
then the SUBSEQUENT prefix-PPO actor update run on each implementation's batch (actor params + optimizer state).
Timing: CUDA-synchronised wall time per call, repetitions, peak GPU memory, critic_fast.STATS reuse counters.
"""
import argparse, copy, copyreg, glob, json, os, sys, time, types
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='R'); ap.add_argument('--impls', default='reference,exact,shared')
ap.add_argument('--reps', type=int, default=1); ap.add_argument('--which', default='actor')   # actor|teacher|all
ap.add_argument('--ppo', type=int, default=1); ap.add_argument('--tag', default='')
ap.add_argument('--kinds', default='freeze,fit'); ap.add_argument('--control', type=int, default=1)
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
from oran_scheduler.rl.portfolio import prefix_training as PT, critic_fast as CF
from oran_scheduler.rl.portfolio.rwt.learner import RWTLearner
from oran_scheduler.rl.portfolio.rwt.runtime import make_actor
from oran_scheduler.utils.physical_rng import restore_rng

CAP = Path(os.environ.get('E2E_CAPTURE_DIR', '/tmp/e2e_capture')) / f'capture_{a.arch}'
cfg = json.loads((ROOT / f'configs/rwt/fullscale/{a.arch.lower()}_15cells_40ue_18prb_512cohorts.json').read_text())
FREEZE = {'reference': PT.freeze_prefix_batch, 'exact': CF.freeze_prefix_batch, 'shared': CF.freeze_prefix_batch}
FIT = {'reference': PT.fit_prefix_values, 'exact': CF.make_fit('exact'), 'shared': CF.make_fit('shared')}


def fresh(critic_state, opt_state=None):
    learner = RWTLearner(a.arch, make_actor(a.arch, 'cuda:0'), cfg)
    learner.critic.load_state_dict(critic_state)
    if opt_state is not None:
        learner.optimizers['critic'].load_state_dict(copy.deepcopy(opt_state))
    return learner


def eq(x, y):
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x.cpu(), y.cpu()))
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(u, v) for u, v in zip(x, y))
    return x == y


def maxdiff(x, y):
    if isinstance(x, torch.Tensor):
        x, y = x.detach().double().cpu(), y.detach().double().cpu()
        d = (x - y).abs().max().item() if x.numel() else 0.
        r = d / max(x.abs().max().item(), 1e-30) if x.numel() else 0.
        return d, r
    if isinstance(x, dict):
        ds = [maxdiff(x[k], y[k]) for k in x]
    elif isinstance(x, (list, tuple)):
        ds = [maxdiff(u, v) for u, v in zip(x, y)]
    else:
        return (0., 0.) if x == y else (abs(x - y), abs(x - y) / max(abs(x), 1e-30))
    return (max((d for d, _ in ds), default=0.), max((r for _, r in ds), default=0.))


def run_fit(cap, impl):
    learner = fresh(cap['critic'], cap['optimizer'])
    critic, opt = learner.critic, learner.optimizers['critic']
    grads = []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def clip(params, *args, **kw):
        params = list(params)
        grads.append([p.grad.detach().clone() if p.grad is not None else None for p in params])
        return orig_clip(params, *args, **kw)
    restore_rng(cap['rng'])
    torch.nn.utils.clip_grad_norm_ = clip
    for k in CF.STATS: CF.STATS[k] = 0
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    try:
        reports = FIT[impl](critic, opt, cap['batch'], epochs=cap['epochs'], loss_scale=cap['loss_scale'])
    finally:
        torch.nn.utils.clip_grad_norm_ = orig_clip
    torch.cuda.synchronize(); sec = time.perf_counter() - t0
    st = opt.state_dict()
    adam = {k: {kk: vv.detach().cpu().clone() for kk, vv in v.items()} for k, v in st['state'].items()}
    return dict(seconds=sec, peak=torch.cuda.max_memory_allocated(), stats=dict(CF.STATS), reports=reports, grads=grads,
                weights={k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}, adam=adam)


def run_freeze(cap, impl):
    learner = fresh(cap['critic'])
    restore_rng(cap['rng'])
    for k in CF.STATS: CF.STATS[k] = 0
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    b = FREEZE[impl](cap['trajectory'], cap['frames'], learner.critic, cap['duals'], trace_lambda=cap['trace_lambda'])
    torch.cuda.synchronize(); sec = time.perf_counter() - t0
    return dict(seconds=sec, peak=torch.cuda.max_memory_allocated(), stats=dict(CF.STATS), batch=b)


def run_ppo(ppo_cap, batch):
    actor = make_actor(a.arch, 'cuda:0'); actor.load_state_dict(ppo_cap['actor'])
    ref = make_actor(a.arch, 'cuda:0'); ref.load_state_dict(ppo_cap['reference']); ref.eval().requires_grad_(False)
    learner = RWTLearner(a.arch, actor, cfg); opt = learner.optimizers['actor']
    opt.load_state_dict(copy.deepcopy(ppo_cap['optimizer']))
    restore_rng(ppo_cap['rng'])
    rep = PT.prefix_ppo_epochs(actor, ref, opt, batch, **ppo_cap['kw'])
    return dict(reports=rep, actor={k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
                opt=copy.deepcopy(opt.state_dict()['state']))


impls = a.impls.split(',')
result = dict(arch=a.arch, gpu=torch.cuda.get_device_name(0), freeze=[], fit=[])
caps = sorted(glob.glob(str(CAP / 'freeze_*.pt')), key=lambda s: int(s.rsplit('_', 1)[1][:-3]))
fits = sorted(glob.glob(str(CAP / 'fit_*.pt')), key=lambda s: int(s.rsplit('_', 1)[1][:-3]))
ppo_cap = torch.load(CAP / 'ppo_0.pt', weights_only=False) if (CAP / 'ppo_0.pt').exists() and a.ppo else None
for kind, files in (('freeze', caps), ('fit', fits)):
    if kind not in a.kinds.split(','):
        continue
    for f in files:
        cap = torch.load(f, weights_only=False)
        if a.which != 'all' and cap['phase'] != a.which:
            continue
        runs = {}
        for impl in (['reference'] if a.control else []) + impls:   # first 'reference' = independent control copy
            key = impl if impl not in runs else impl + '#control'
            outs = [(run_freeze if kind == 'freeze' else run_fit)(cap, impl) for _ in range(a.reps)]
            runs[key] = outs[0]; runs[key]['all_seconds'] = [o['seconds'] for o in outs]
            print(kind, Path(f).name, key, f"{min(o['seconds'] for o in outs):.2f}s", flush=True)
        R0 = runs['reference']
        entry = dict(file=Path(f).name, phase=cap['phase'], impls={})
        for key, r in runs.items():
            e = dict(seconds=r['all_seconds'], peak_gpu_MiB=r['peak'] / 2**20, stats=r['stats'])
            if kind == 'freeze':
                b, b0 = r['batch'], R0['batch']
                e.update(rows=len(b.examples) + len(b.frames),
                         initial_values_equal=eq(b.initial_values, b0.initial_values), targets_equal=eq(b.targets, b0.targets),
                         advantages_equal=b.advantages == b0.advantages, scale_equal=b.advantage_scale == b0.advantage_scale,
                         examples_equal=len(b.examples) == len(b0.examples))
                e['bitwise'] = all(e[k] for k in ('initial_values_equal', 'targets_equal', 'advantages_equal', 'scale_equal'))
                if ppo_cap is not None and cap['phase'] == 'actor' and key in ('reference', 'reference#control', impls[-1]):
                    r['ppo'] = run_ppo(ppo_cap, b)
                    if 'ppo' in R0 and key != 'reference':
                        e['subsequent_actor_update_equal'] = eq(r['ppo']['actor'], R0['ppo']['actor']) and eq(r['ppo']['opt'], R0['ppo']['opt']) \
                            and r['ppo']['reports'] == R0['ppo']['reports']
            else:
                e.update(reports=r['reports'], reports_equal=r['reports'] == R0['reports'],
                         losses_equal=[x['loss'] == y['loss'] for x, y in zip(r['reports'], R0['reports'])],
                         grads_before_clip_equal=eq(r['grads'], R0['grads']), grads_before_clip_maxdiff=maxdiff(r['grads'], R0['grads']),
                         adam_equal=eq(r['adam'], R0['adam']), adam_maxdiff=maxdiff(r['adam'], R0['adam']),
                         weights_equal=eq(r['weights'], R0['weights']), weights_maxdiff=maxdiff(r['weights'], R0['weights']),
                         epochs=cap['epochs'], rows=len(cap['batch'].examples) + len(cap['batch'].frames))
                names = [n for n, _ in fresh(cap['critic']).critic.named_parameters()]
                def l2rel(xs, ys):
                    num = sum(float((x.double() - y.double()).square().sum()) for x, y in zip(xs, ys) if x is not None)
                    den = sum(float(y.double().square().sum()) for y in ys if y is not None)
                    return (num ** .5) / max(den ** .5, 1e-300)
                e['grads_before_clip_l2_relative_per_epoch'] = [l2rel(g, g0) for g, g0 in zip(r['grads'], R0['grads'])]
                wk = list(R0['weights'])
                e['weights_l2_relative'] = l2rel([r['weights'][k] for k in wk], [R0['weights'][k] for k in wk])
                worst = []
                for k in wk:
                    x, y = r['weights'][k].double(), R0['weights'][k].double()
                    worst.append((float((x - y).abs().max()), k, float(y.abs().max())))
                worst.sort(reverse=True)
                e['weights_worst_abs'] = worst[:3]
                if r['grads']:
                    gw = []
                    for n, x, y in zip(names, r['grads'][0], R0['grads'][0]):
                        if x is not None:
                            gw.append((float((x.double() - y.double()).abs().max()), n, float(y.double().abs().max()),
                                       float((x.double() - y.double()).norm() / max(float(y.double().norm()), 1e-300))))
                    gw.sort(key=lambda z: -z[3]); e['epoch0_grad_worst_relative_tensors'] = gw[:3]
                e['bitwise'] = e['reports_equal'] and e['grads_before_clip_equal'] and e['adam_equal'] and e['weights_equal']
                if not e['bitwise']:     # first divergence
                    for ep, (g, g0) in enumerate(zip(r['grads'], R0['grads'])):
                        if not eq(g, g0):
                            e['first_divergence'] = dict(epoch=ep, what='gradient before clipping', maxdiff=maxdiff(g, g0)); break
            entry['impls'][key] = e
        result[kind].append(entry)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('seconds', 'bitwise', 'stats', 'first_divergence', 'weights_maxdiff', 'subsequent_actor_update_equal')}
                          for k, v in entry['impls'].items()}, default=str), flush=True)
        del cap, runs
out = ROOT / 'e2e_opt/results' / f'critic_replay_{a.arch}_{a.which}{a.tag}.json'
out.write_text(json.dumps(result, indent=1, default=str))
print('wrote', out)
