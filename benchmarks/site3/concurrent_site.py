#!/usr/bin/env python3
"""Mode C -- scheduling and learning CONCURRENTLY for ONE three-cell site (X-C), trace replay on shared hardware.

* Learner: a separate process (learn_site.py --repeat R --publish-dir) running genuine X-C site updates on the
  captured behaviour-consistent site trajectories, publishing usable weights (atomic file) after every update.
* Scheduler (this process): site observations ARRIVE on a fixed slot clock (one site TTI = 3 sector records every
  --slot-ms, default 0.5 ms), independent of when the previous decision finished (open-loop arrivals, FIFO queue).
  For each arrival: the three cells' grant paths (as mode A). Before each slot the scheduler checks for newly
  published weights and loads them (load time and policy-version lag recorded).
Same GPU (CUDA time-slicing between two processes), 4 allocated CPU cores. Deadlines: site-wide slot budget
(--slot-ms) and the provisional 0.1 ms planning target, both evaluated SITE-WIDE (last of the three grants) and
per cell. Trace-replay evidence: observations repeat the captured 32 site TTIs cyclically.
"""
import argparse, copyreg, json, os, subprocess, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
X = Path.home() / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--fixture', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--arrivals', type=int, default=600); ap.add_argument('--slot-ms', type=float, default=0.5)
ap.add_argument('--learner-repeat', type=int, default=3); ap.add_argument('--no-learner', action='store_true')
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); PUB = OUT / 'published'
for p in (X / 'scripts', X / 'src', X):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.portfolio.world_policy import act_portfolio_world
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
from oran_scheduler.utils.physical_rng import policy_generator
from run_phase4_portfolio_world_smoke import ACTORS

FX = Path(a.fixture); dev = 'cuda:0'
meta = json.loads((FX / 'capture_meta.json').read_text())
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
seeds = {k: c['cohort_seed'] for k, c in enumerate(meta['cohorts'])}
slots = {}
for r in inputs:
    slots.setdefault((r['cohort'], r['tti']), []).append(r)
slots = [sorted(slots[k], key=lambda z: z['cell']) for k in sorted(slots)]
actor = ACTORS['X']().to(dev)
saved = unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))
actor.load_state_dict(saved['learner']['modules']['actor']); actor.eval()


def cell(r):
    kw = dict(r['kwargs']); kw.pop('greedy', None); kw.pop('generator', None)
    kw['state'] = _tree_copy(kw['state'], dev); kw['reported_csi'] = _tree_copy(kw['reported_csi'], dev)
    if kw.get('x_rates') is not None: kw['x_rates'] = kw['x_rates'].to(dev)
    step = act_portfolio_world(actor=actor, greedy=False, generator=policy_generator(seeds[r['cohort']], 'X', r['cell'], r['tti'], dev), **kw)
    alloc = step.physical_action.physical.decision.allocation.candidate_by_user_slot.cpu()
    return alloc


with torch.no_grad():                                   # warm-up (kernels, allocator) outside the measurement
    for r in slots[0]:
        cell(r)
torch.cuda.synchronize()
learner = None
if not a.no_learner:
    env = dict(os.environ, OMP_NUM_THREADS='1')
    learner = subprocess.Popen([sys.executable, '-u', str(HERE / 'learn_site.py'), '--fixture', str(FX), '--out', str(OUT / 'learner.json'),
                                '--repeat', str(a.learner_repeat), '--publish-dir', str(PUB)], stdout=open(OUT / 'learner.log', 'w'),
                               stderr=subprocess.STDOUT, env=env)
    while not (OUT / 'learner.log').exists() or (OUT / 'learner.log').stat().st_size == 0:   # learner process up
        time.sleep(0.05)
slot_s = a.slot_ms / 1e3
rec = []; loads = []; version_seen = None
t0 = time.perf_counter(); wall0 = time.time()
with torch.no_grad():
    for i in range(a.arrivals):
        arrival = t0 + i * slot_s
        now = time.perf_counter()
        if now < arrival:
            time.sleep(max(0.0, arrival - now - 0.0002))
            while time.perf_counter() < arrival:
                pass
        wf = PUB / 'weights.pt'
        if wf.exists():
            m = wf.stat().st_mtime_ns
            if m != version_seen:
                tl = time.perf_counter()
                sd = torch.load(wf, map_location='cpu', weights_only=True); actor.load_state_dict(sd); torch.cuda.synchronize()
                loads.append(dict(at_arrival=i, load_s=time.perf_counter() - tl, wall=time.time())); version_seen = m
        start = time.perf_counter(); per = []
        for r in slots[i % len(slots)]:
            cell(r); per.append(time.perf_counter() - arrival)
        done = time.perf_counter()
        rec.append(dict(i=i, arrival=arrival - t0, start=start - t0, done=done - t0, latency=done - arrival, queue=start - arrival,
                        per_cell_latency=per, wall=wall0 + (start - t0)))
end_wall = time.time()
lrows = []
if learner is not None:
    learner.wait(timeout=1800)
    if (OUT / 'learner.json').exists():
        lrows = json.load(open(OUT / 'learner.json'))['rows']
lat = sorted(r['latency'] for r in rec)
q = lambda p: lat[min(len(lat) - 1, int(round(p * (len(lat) - 1))))]
def runs(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0; best = max(best, cur)
    return best
miss_slot = [r['latency'] > slot_s for r in rec]; miss_100 = [r['latency'] > 1e-4 for r in rec]
updates_during = [r for r in lrows if r.get('accepted') and wall0 <= r.get('wall_clock_end', 0) <= end_wall]
summary = dict(arrivals=len(rec), slot_ms=a.slot_ms, latency_ms=dict(p50=1e3 * q(.5), p95=1e3 * q(.95), p99=1e3 * q(.99),
               p999=(1e3 * q(.999) if len(rec) >= 1000 else None), max=1e3 * lat[-1]),
               deadline_misses_site_slot=sum(miss_slot), longest_miss_run_site_slot=runs(miss_slot),
               deadline_misses_100us_site=sum(miss_100), longest_miss_run_100us=runs(miss_100),
               service_ms_per_slot_p50=1e3 * sorted(r['done'] - r['start'] for r in rec)[len(rec) // 2],
               final_queue_slots=round((rec[-1]['done'] - rec[-1]['arrival']) / slot_s),
               weight_loads=loads, learner_updates_completed=len([r for r in lrows if r.get('accepted')]),
               learner_updates_completed_while_scheduling=len(updates_during),
               learner_rows=[{k: r.get(k) for k in ('repeat', 'cohort', 'update_seconds', 'publish_seconds', 'accepted', 'gate', 'wall_clock_end')} for r in lrows],
               scheduling_window_wall_s=end_wall - wall0, learner=not a.no_learner)
(OUT / 'concurrent.json').write_text(json.dumps(dict(summary=summary, records=rec), indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ('learner_rows', 'weight_loads')}))
