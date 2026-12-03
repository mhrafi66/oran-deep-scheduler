#!/usr/bin/env python3
"""W learner replay on the captured fixture: stage A (imitate on the real teacher episode) or stage B (native
actor_update on the real fresh-policy actor trajectory: V-MPO epochs, exact KL checks, eta/alpha duals, rollback,
critic fit). One arm per process; identical learner state + RNG for every arm; CUDA-synchronised timers.

--reject: CONTROLLED REJECTION case -- the V-MPO KL budget (prices.epsilon_kl) is reduced IN MEMORY to --reject-eps so
the post-step exact KL exceeds it; the source must roll back actor weights + optimizer moments and update alpha.
"""
import argparse, copy, copyreg, hashlib, json, os, time, types
from collections import defaultdict
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--stage', choices=['imitate', 'actor_update'], required=True)
ap.add_argument('--actor-impl', default='reference'); ap.add_argument('--vmpo-impl', default='reference')
ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--reject', action='store_true'); ap.add_argument('--reject-eps', type=float, default=1e-7)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
if (OUT / f'w_{a.tag}.json').exists():
    raise FileExistsError(f'refusing to overwrite {OUT / f"w_{a.tag}.json"}')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
from oran_scheduler.rl.portfolio import w_train_fast as WF, w_adaptive_vmpo as WAV
from oran_scheduler.rl.portfolio.rwt import learner as LM, runtime as RT
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import restore_rng, capture_rng

FX = Path(a.fixture)
impl = WF.install(a.actor_impl, a.vmpo_impl)
CK = Path.home() / 'oran-rwt-long-15cells-20261119T211737Z/w/segment-1/cohort_012.pt'
cfg = unpack(torch.load(CK, map_location='cpu', weights_only=True))['contract']['config']
meta = json.loads((FX / 'capture_meta.json').read_text())
st = torch.load(FX / 'learner_state_before.pt', map_location='cpu', weights_only=False)
learner = LM.RWTLearner('W', RT.make_actor('W', 'cuda:0'), cfg)
learner.load_state_dict(copy.deepcopy(st['learner'])); restore_rng(st['rng'])
learner.prepare_collection()
T = defaultdict(float); N = defaultdict(int); grads = []


def sync():
    torch.cuda.synchronize()


def timed(owner, name, label):
    fn = getattr(owner, name)

    def w(*x, **k):
        sync(); t = time.perf_counter()
        try:
            return fn(*x, **k)
        finally:
            sync(); T[label] += time.perf_counter() - t; N[label] += 1
    setattr(owner, name, w)


timed(WAV, '_whole_world_replay_and_reference_kl', 'replay_and_reference_kl')
timed(LM, 'w_adaptive_vmpo_step', 'w_adaptive_vmpo_step')
timed(LM.RWTLearner, 'fit_w_values', 'critic fit_w_values')
orig_clip = torch.nn.utils.clip_grad_norm_


def clip(params, *x, **k):
    params = list(params); grads.append([q.grad.detach().clone() if q.grad is not None else None for q in params])
    return orig_clip(params, *x, **k)


torch.nn.utils.clip_grad_norm_ = clip
data = torch.load(FX / ('teacher_data.pt' if a.stage == 'imitate' else 'actor_data.pt'), map_location='cpu', weights_only=False)
prices = torch.load(FX / 'prices.pt', map_location='cpu', weights_only=False)
if a.reject:
    learner.prices.epsilon_kl = a.reject_eps
torch.cuda.reset_peak_memory_stats(); sync(); t0 = time.perf_counter(); c0 = time.process_time()
if a.stage == 'imitate':
    rows = learner.imitate(data, factor=meta['phase']['imitation_factor'])
else:
    rows = learner.actor_update(data, prices)
sync(); wall = time.perf_counter() - t0; cpu = time.process_time() - c0
torch.nn.utils.clip_grad_norm_ = orig_clip


def dig(x):
    h = hashlib.sha256()
    def walk(v, k=''):
        if isinstance(v, torch.Tensor):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v, dict):
            for kk in sorted(v, key=str): walk(v[kk], f'{k}/{kk}')
        elif isinstance(v, (list, tuple)):
            for i, vv in enumerate(v): walk(vv, f'{k}[{i}]')
        else:
            h.update(f'{k}={v!r}'.encode())
    walk(x); return h.hexdigest()


endpoint = dict(actor=learner.actor.state_dict(), critic=learner.critic.state_dict(),
                optimizers={k: o.state_dict() for k, o in learner.optimizers.items()},
                prices=learner.prices.state_dict() if hasattr(learner.prices, 'state_dict') else None, rng=capture_rng(), grads=grads)
torch.save(endpoint, FX / f'endpoint_{a.tag}.pt')
res = dict(stage=a.stage, tag=a.tag, impl=dict(actor=impl[0], vmpo=impl[1]), reject_case=a.reject, fixture=meta,
           pure_learner_seconds=wall, cpu_seconds=cpu, stages=dict(T), calls=dict(N), peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
           rows=rows, stats=dict(WF.STATS),
           digests=dict(actor=dig(learner.actor.state_dict()), critic=dig(learner.critic.state_dict()),
                        optimizers={k: dig(o.state_dict()) for k, o in learner.optimizers.items()},
                        prices=dig(endpoint['prices']), rng=dig(endpoint['rng']), grads=dig(grads)))
(OUT / f'w_{a.tag}.json').write_text(json.dumps(res, indent=1, default=str))
acc = [r.get('accepted') for r in rows.get('actor', [])] if isinstance(rows, dict) else None
print(json.dumps(dict(tag=a.tag, stage=a.stage, impl=impl, seconds=wall, stages={k: round(v, 2) for k, v in T.items()},
                      accepted=acc, peak_MiB=res['peak_gpu_MiB'])), flush=True)
