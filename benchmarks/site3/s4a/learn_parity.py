#!/usr/bin/env python3
"""PURE LOCAL TRAINING batch curve for the X-C three-cell site learner (Stage 3f revision, boundary 4).

Input: mature, closed, timestamped three-cell site cohorts (16 site TTIs each) captured under ONE behaviour-policy
version (the cand_b0 snapshot actor; no update between cohorts), first-ACK feedback already drained. Sionna, rollout
generation, scheduling inference and ACK waiting are excluded.

Configurations (all keep first-ACK cell credit I[t,c] = D[t+ack_delay-1, c] and the native PPO / trust guards):
  window  (= the 16-slot baseline; the deployed X-C schedule): the first cohort fills the per-(TTI, cell) credit window,
          the next cohort is one native per-cohort PPO update (16 unique site slots per optimizer update).
  block K (training-policy VARIANT: more experience per update): x_credit.baseline = 'block_loo', block_cohorts = K
          -- the source's native block mode: K cohorts collected under the unchanged actor, leave-one-out credit
          baselines, ONE pooled PPO update over 16*K unique site slots (pooled_prefix_ppo_epochs).
Timed separately (CUDA-synchronised): staging (site filtering of each cohort; disk load reported apart), credit +
baselines, behaviour-likelihood replay check + PPO epochs (mandatory, inside the PPO call), diagnostics (surrogate
gradients / sign-flip agreement: not needed to produce weights), publication (state_dict -> host -> atomic file).
Vectorising the SAME update is not measured: the X-C PPO replays each recorded decision with the data-dependent
X actor one decision at a time and no exact batched replay exists in the source (Stage 3e: keep reference).
"""
import argparse, copy, copyreg, hashlib, json, os, resource, sys, time, types
from dataclasses import replace
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
ap = argparse.ArgumentParser()
ap.add_argument('--fixtures', nargs='+', required=True, help='fixture dirs in cohort order (cohort{k}_trajectory.pt each)')
ap.add_argument('--config', required=True, choices=['window', 'block'])
ap.add_argument('--block', type=int, default=4); ap.add_argument('--out', required=True)
ap.add_argument('--publish-dir', default=None)
ap.add_argument('--grouped', type=int, default=0, help='Stage 4a: concurrent multi-stream replay with N workers (0 = original)')
ap.add_argument('--procs', type=int, default=0, help='Stage 4a exact variant: process-parallel replay with N worker processes')
ap.add_argument('--nograd-only', action='store_true', help='exact variant: group only the no-grad replays (behaviour + post-epoch checks)')
ap.add_argument('--prefetch', type=int, default=0, help='exact general variant: grouped prefetch of no-grad replays with N streams')
ap.add_argument('--warm', action='store_true', help='untimed warm-up replay (forward+backward, grads zeroed; no RNG/optimizer/weight change) before the timed update, for BOTH implementations')
ap.add_argument('--digests', default=None, help='write replay/grad/weight/optimizer/RNG digests here')
a = ap.parse_args()
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio import integrated_training as IT
from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import bootstrap, restore_rng
from run_phase4_portfolio_world_smoke import ACTORS
SITE = (0, 1, 2); dev = 'cuda:0'
files = []
for fx in a.fixtures:
    fx = Path(fx); meta = json.loads((fx / 'capture_meta.json').read_text())
    files += [(fx / f'cohort{k}_trajectory.pt', c['index'], c['cohort_seed']) for k, c in enumerate(meta['cohorts'])]
snapshot = json.loads((Path(a.fixtures[0]) / 'capture_meta.json').read_text())['snapshot']
need = 2 if a.config == 'window' else a.block
if len(files) < need:
    sys.exit(f'need {need} cohorts, have {len(files)}')
files = files[:need]
cfg = json.loads((X / 'configs/temporal/X_credit.json').read_text())
cs = json.loads(json.dumps(cfg)); cs['temporal']['active_cells'] = 3; cs['active_cells'] = 3
if a.config == 'block':
    cs['x_credit'] = dict(cs['x_credit'], baseline='block_loo', block_cohorts=a.block)
saved = unpack(torch.load(snapshot, map_location='cpu', weights_only=False))
bootstrap(cfg['seed'], 'X')
actor = ACTORS['X']().to(dev)
learner = IndependentLearner('X', actor, cs)
actor.load_state_dict(saved['learner']['modules']['actor'])
learner.optimizers['actor'].load_state_dict(copy.deepcopy(saved['learner']['optimizers']['actor']))
learner.world_ttis = saved['learner']['world_ttis']; learner.version = saved['learner']['version']
if 'rng' in saved: restore_rng(saved['rng'])

import hashlib as _h
from oran_scheduler.rl.portfolio import prefix_training as PT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_ppo as GP
DIG = dict(replays=[], grads=[], impl=('prefetch%d' % a.prefetch) if a.prefetch else ('procs%d' % a.procs) if a.procs else (('grouped%d' % a.grouped) + ('_nogradonly' if a.nograd_only else '')) if a.grouped else 'original')
SNAP_INDEX = {}
def _dg(*ts):
    return _h.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes() for t in ts)).hexdigest()[:20]
_rc = PT.replay_components
def rc(actor_, snap):
    out = _rc(actor_, snap)
    DIG['replays'].append((SNAP_INDEX.get(id(snap), -1), _dg(*out), bool(torch.is_grad_enabled())))
    return out
from oran_scheduler.rl.portfolio import x_evidence_gate as XEG
PT.replay_components = rc; GP.replay_components = rc; XEG.replay_components = rc
_clip = torch.nn.utils.clip_grad_norm_
def clip(params, max_norm, *x, **k):
    params = list(params)
    DIG['grads'].append(_dg(*[p.grad for p in params if p.grad is not None]))
    return _clip(params, max_norm, *x, **k)
torch.nn.utils.clip_grad_norm_ = clip
import procgroup_ppo as PP
import prefetch_replay as PF
if a.prefetch:
    _pf = PF.wrap(rc, a.prefetch)
    PT.replay_components = _pf; XEG.replay_components = _pf
if a.procs:
    POOL = PP.ReplayPool(a.procs, [str(X / 'scripts'), str(X / 'src'), str(X)])
    IT.prefix_ppo_epochs = PP.make_prefix_ppo_epochs(POOL)
    IT.surrogate_gradient = PP.make_surrogate_gradient(POOL)
if a.grouped:
    IT.prefix_ppo_epochs = GP.make_prefix_ppo_epochs(a.grouped, group_grad=not a.nograd_only)
    if not a.nograd_only:
        IT.surrogate_gradient = GP.make_surrogate_gradient(a.grouped)
T = {}
def timed(owner, name, label):
    fn = getattr(owner, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try:
            return fn(*x, **k)
        finally:
            torch.cuda.synchronize(); T[label] = T.get(label, 0.) + time.perf_counter() - t
    setattr(owner, name, w)
timed(IT, 'prefix_ppo_epochs', 'ppo_mandatory')
timed(IT, 'pooled_prefix_ppo_epochs', 'ppo_mandatory')
timed(IT, 'surrogate_gradient', 'diagnostic_surrogate_gradients')
timed(IT, 'sign_flip_agreement', 'diagnostic_sign_flip')
timed(IT, 'block_batches', 'credit_and_baselines')
from oran_scheduler.rl.portfolio import x_credit as XC
timed(XC.CreditWindow, 'batch', 'credit_and_baselines'); timed(XC.CreditWindow, 'push', 'credit_and_baselines')


def site_traj(tr):
    return replace(tr, records=tuple(replace(r, actors={c: s for c, s in r.actors.items() if c in SITE}) for r in tr.records))


WARM_S = None
rows = []; load_s = stage_s = 0.; unique_slots = decisions = genuine = 0; cohorts_used = []
torch.cuda.reset_peak_memory_stats()
for path, index, seed in files:
    t = time.perf_counter(); d = torch.load(path, map_location='cpu', weights_only=False); load_s += time.perf_counter() - t
    t = time.perf_counter(); tr = site_traj(d['trajectory']); stage_s += time.perf_counter() - t
    for _r in tr.records:
        for _c, _s in sorted(_r.actors.items()): SNAP_INDEX[id(_s)] = (_r.tti_index, _c)
    if a.prefetch:
        _mine = [_s for _r in tr.records for _c, _s in sorted(_r.actors.items())]
        if a.config == 'window':
            _pf.register(_mine)
        else:
            _REG = (_REG if '_REG' in dir() else []) + _mine; _pf.register(_REG)
    if a.warm and index == files[-1][1]:
        _snaps = [_s for _r in tr.records for _c, _s in sorted(_r.actors.items())]
        _w0 = time.perf_counter(); _sd = copy.deepcopy(learner.actor.state_dict())
        if a.procs:
            POOL.snaps(_snaps); POOL.weights(learner.actor); POOL._scatter('nograd', list(range(len(_snaps))))
            POOL._scatter('ppo', [(i, [0.] * len(s_.old_components)) for i, s_ in enumerate(_snaps)], (.1, 0., 1, 1.))
        else:
            for _s in _snaps:
                _n, _e = _rc(learner.actor, _s); (_n.sum() + _e.sum()).backward()
                with torch.no_grad(): _rc(learner.actor, _s)
            learner.actor.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); WARM_S = time.perf_counter() - _w0
        assert all(torch.equal(_sd[k], v) for k, v in learner.actor.state_dict().items())
    T.clear(); torch.cuda.synchronize(); t0 = time.perf_counter()
    upd = learner.update(tr, d['frames'], d['duals'], cohort_seed=d['cohort_seed'])
    torch.cuda.synchronize(); sec = time.perf_counter() - t0
    gate = upd.get('x_gate') or {}
    actor_rows = [r for r in (upd.get('actor') or []) if isinstance(r, dict)]
    n_slots = len(tr.records); n_dec = sum(len(r.actors) for r in tr.records); n_gen = sum(int(s.genuine.sum()) for r in tr.records for s in r.actors.values())
    unique_slots += n_slots; decisions += n_dec; genuine += n_gen; cohorts_used.append(index)
    rows.append(dict(cohort_index=index, cohort_seed=seed, site_slots=n_slots, cell_records=n_dec, genuine_components=n_gen, call_seconds=sec, stages=dict(T), decision=gate.get('decision'),
                     epochs_run=len(actor_rows), accepted=[r.get('accepted') for r in actor_rows],
                     reasons=[r.get('reason') for r in actor_rows if r.get('reason')], p_value=gate.get('p_value'), reports=actor_rows, gate_info={k: v for k, v in gate.items() if k != 'decision'}))
    del d
    print(json.dumps(rows[-1], default=str), flush=True)
upd_row = rows[-1]
t = time.perf_counter()
sd = {k: v.detach().cpu().clone() for k, v in learner.actor.state_dict().items()}
if a.publish_dir:
    Path(a.publish_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path(a.publish_dir) / '.w.tmp'; torch.save(sd, tmp); os.replace(tmp, Path(a.publish_dir) / 'weights.pt')
publish_s = time.perf_counter() - t
mand = upd_row['stages'].get('ppo_mandatory', 0.) + upd_row['stages'].get('credit_and_baselines', 0.)
diag = upd_row['stages'].get('diagnostic_surrogate_gradients', 0.) + upd_row['stages'].get('diagnostic_sign_flip', 0.)
trained_slots = unique_slots if a.config == 'block' else upd_row['site_slots']
rec_upd = decisions if a.config == 'block' else upd_row['cell_records']; gen_upd = genuine if a.config == 'block' else upd_row['genuine_components']
total_update = upd_row['call_seconds'] + publish_s
res = dict(config=a.config, block=(a.block if a.config == 'block' else 1), cohorts=cohorts_used,
           behaviour_policy=f'one version: {snapshot} (no update between cohorts)',
           credit='first-ACK cell credit, lag = ack_delay-1 = %d' % learner.x_credit_lag,
           baseline=('per-(TTI,cell) window from the previous cohort' if a.config == 'window' else f'leave-one-out over the {a.block} block cohorts'),
           unique_site_slots_consumed=unique_slots, unique_site_slots_in_update=trained_slots,
           cell_records_in_update=rec_upd, genuine_components_in_update=gen_upd, cell_records_consumed=decisions, optimizer_steps=sum(1 for x in upd_row['accepted'] if x),
           epochs_run=upd_row['epochs_run'], accepted=upd_row['accepted'], reasons=upd_row['reasons'], microbatches=1,
           update_call_s=upd_row['call_seconds'], mandatory_s=mand, diagnostic_s=diag, publish_s=publish_s,
           staging_filter_s=stage_s, disk_load_s_excluded=load_s, stages=upd_row['stages'],
           total_update_s=total_update,
           unique_site_slots_per_s=trained_slots / total_update, fraction_of_2000_slot_per_s_stream=trained_slots / total_update / 2000.,
           time_to_new_weights_after_last_mature_slot_s=total_update,
           peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20, peak_host_rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
           actor_sha256=hashlib.sha256(b''.join(v.numpy().tobytes() for v in sd.values())).hexdigest(), rows=rows,
           gpu=torch.cuda.get_device_name(0))
res['warmup_s_excluded'] = WARM_S; res['impl'] = DIG['impl']; res['grouped_stats'] = dict(GP.STATS); res['procs_stats'] = dict(PP.STATS); res['prefetch_stats'] = dict(PF.STATS)
res['update_reports'] = rows[-1].get('reports')
Path(a.out).write_text(json.dumps(res, indent=1, default=str))
if a.digests:
    opt = learner.optimizers['actor'].state_dict()
    DIG['weights'] = res['actor_sha256']
    DIG['optimizer'] = _dg(*[v for st in opt['state'].values() for v in st.values() if isinstance(v, torch.Tensor)])
    DIG['optimizer_steps'] = [float(st['step']) for st in opt['state'].values()][:3]
    DIG['rng_cpu'] = _dg(torch.get_rng_state()); DIG['rng_cuda'] = _dg(torch.cuda.get_rng_state())
    DIG['reports'] = [r.get('reports') for r in rows]
    json.dump(DIG, open(a.digests, 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'stages')}, default=str))
