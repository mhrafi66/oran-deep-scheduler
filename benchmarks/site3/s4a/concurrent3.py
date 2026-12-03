#!/usr/bin/env python3
"""CONTINUOUS LEARNING UNDER CONTENTION (Stage 3f revision, boundary 5) -- X-C, one 3-cell site, stated hardware.

Scheduler (this process): the best measured exact site scheduler -- X-C greedy (deployment decoder) with the exact
optimized CUDA-graph actor (XCudaGraphGreedy, decision-identical to the reference), one shared device copy of the published
report per slot, unchanged legality/HARQ bridge and transmitter freeze, grant copied to host. Site slots ARRIVE on an
independent clock every --slot-ms (default 0.5 ms). Service discipline: newest-first -- when the scheduler becomes free it
serves the newest arrived slot and DROPS every older unserved slot (a stale observation cannot produce a useful grant);
dropped slots count as deadline misses. Per served slot: actor-only time (CUDA events around the actor call, no extra
synchronisation), full grant latency (arrival -> third grant on host), service time and queueing delay.
Learner (separate process, OMP_NUM_THREADS=1): learn_batch.py with the chosen configuration, repeated; each run is a
genuine X-C update from the snapshot on mature captured site cohorts (stand-in for the live stream: the live scheduler
cannot produce Sionna feedback in real time), publishing weights atomically; the scheduler loads them in place between slots.
"""
import argparse, copyreg, importlib.util, json, os, subprocess, sys, time, types
from pathlib import Path
copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
ap = argparse.ArgumentParser()
ap.add_argument('--fixture', required=True); ap.add_argument('--learner-fixtures', nargs='+', required=True)
ap.add_argument('--learner-config', default='window'); ap.add_argument('--learner-block', type=int, default=1)
ap.add_argument('--learner-runs', type=int, default=2); ap.add_argument('--seconds', type=float, default=0., help='0 = until learner done')
ap.add_argument('--slot-ms', type=float, default=0.5); ap.add_argument('--out', required=True); ap.add_argument('--no-learner', action='store_true')
ap.add_argument('--max-seconds', type=float, default=900.)
ap.add_argument('--fast-grant', action='store_true', help='Stage 4a: site-only report + freeze_fast (NOSYNC), bitwise grants')
ap.add_argument('--learner-prefetch', type=int, default=0, help='Stage 4a: exact grouped no-grad prefetch in the learner')
a = ap.parse_args()
H = Path.home(); TREE = H / 'ORAN_X_Credit_CHPC_20261123/oran-phase4-integrated'
FAST = H / 'ORAN_X_Inference_Optimization/src/oran_scheduler/rl/portfolio/x_fast.py'
HERE = Path(__file__).resolve().parent
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); PUB = OUT / 'published'
for p in (TREE / 'scripts', TREE / 'src', TREE):
    sys.path.insert(0, str(p))
sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from oran_scheduler.rl.phase6_r_actor import from_phase4
from oran_scheduler.rl.portfolio import physical_bridge as PB
from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
from oran_scheduler.rl.portfolio.x_actor import x_public_aux_from_state
from oran_scheduler.simulator.phase6_r_phy_bridge import shortlist_with_required_retries
from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
sys.path.insert(0, str(HERE))
import fast_grant as FG
from oran_scheduler.simulator import phase6_r_phy_bridge as RB
if a.fast_grant:
    FG.NOSYNC = True; RB.freeze_transmitter_from_report = FG.freeze_fast
PIN = {}
dev = torch.device('cuda:0')
spec = importlib.util.spec_from_file_location('oran_scheduler.rl.portfolio.x_fast', FAST)
mod = importlib.util.module_from_spec(spec); mod.__package__ = 'oran_scheduler.rl.portfolio'; sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
FX = Path(a.fixture); meta = json.loads((FX / 'capture_meta.json').read_text())
actor = mod.XCompletionBundleActorFast().to(dev)
actor.load_state_dict(unpack(torch.load(meta['snapshot'], map_location='cpu', weights_only=False))['learner']['modules']['actor'], strict=False)
actor.eval(); runner = mod.XCudaGraphGreedy(actor)
inputs = torch.load(FX / 'site_inputs.pt', map_location='cpu', weights_only=False)
slots = {}
for r in inputs:
    slots.setdefault((r['cohort'], r['tti']), []).append(r)
slots = [sorted(slots[k], key=lambda z: z['cell']) for k in sorted(slots)]
E0, E1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def serve(slot):
    report = FG.site_report(slot[0]['kwargs']['reported_csi'], slice(0, 120), dev, pinned_cache=PIN) if a.fast_grant else _tree_copy(slot[0]['kwargs']['reported_csi'], dev)
    actor_ms = 0.
    for r in slot:
        kw = r['kwargs']; state = _tree_copy(kw['state'], dev); rates = kw['x_rates'].to(dev)
        state.require_training_ready()
        ids = shortlist_with_required_retries(state, tuple(int(u) for u in kw['shortlist']))
        obs = from_phase4(state.tensors, ids).to(dev)
        aux = x_public_aux_from_state(state=state, obs=obs, reported_rates=rates, rate_source=kw['x_rate_source'], data_re_per_rbg=kw['x_data_re_per_rbg'])
        E0.record(); trace = runner(obs, aux); E1.record(); E1.synchronize(); actor_ms += E0.elapsed_time(E1)
        phys = PB.bridge_portfolio_action(architecture='X', state=state, observation=obs, trace=trace, reported_csi=report,
                                          local_to_global=kw['local_to_global'], serving_cell_index=kw['serving_cell_index'],
                                          tx_power_w=kw['tx_power_w'], noise_power_w=kw['noise_power_w'],
                                          subcarriers_per_rbg=kw['subcarriers_per_rbg'], rbg_subcarrier_spans=kw['rbg_subcarrier_spans'])
        phys.physical.decision.allocation.candidate_by_user_slot.cpu(); _tree_copy(phys.physical.transmission, 'cpu')
    return actor_ms


with torch.inference_mode():
    for s in slots[:4]:
        serve(s)
torch.cuda.synchronize()
learner = None
if not a.no_learner:
    script = (f"for i in $(seq 1 {a.learner_runs}); do {sys.executable} -u {HERE / 'learn_parity.py'} --fixtures {' '.join(a.learner_fixtures)} "
              f"--config {a.learner_config} --block {a.learner_block} --prefetch {a.learner_prefetch} --grouped 0 --out {OUT}/learner_$i.json --publish-dir {PUB}; done")
    learner = subprocess.Popen(['bash', '-c', script], stdout=open(OUT / 'learner.log', 'w'), stderr=subprocess.STDOUT,
                               env=dict(os.environ, OMP_NUM_THREADS='1'))
slot_s = a.slot_ms / 1e3
served = []; loads = []; seen = None; last = -1; dropped = 0
t0 = time.perf_counter(); wall0 = time.time()
with torch.inference_mode():
    while True:
        now = time.perf_counter() - t0
        if a.seconds and now >= a.seconds: break
        if not a.seconds and (learner is None or learner.poll() is not None): break
        if now > a.max_seconds: break
        wf = PUB / 'weights.pt'
        if wf.exists() and wf.stat().st_mtime_ns != seen:
            tl = time.perf_counter(); seen = wf.stat().st_mtime_ns
            actor.load_state_dict(torch.load(wf, map_location='cpu', weights_only=True), strict=False); torch.cuda.synchronize()
            loads.append(dict(t=tl - t0, load_s=time.perf_counter() - tl, wall=time.time(), published_wall=seen / 1e9))
        i = int((time.perf_counter() - t0) / slot_s)            # newest arrived slot
        if i <= last:
            continue
        dropped += i - last - 1; last = i
        start = time.perf_counter()
        actor_ms = serve(slots[i % len(slots)])
        done = time.perf_counter()
        served.append(dict(i=i, arrival=i * slot_s, start=start - t0, done=done - t0, queue_ms=1e3 * (start - t0 - i * slot_s),
                           service_ms=1e3 * (done - start), latency_ms=1e3 * (done - t0 - i * slot_s), actor_ms=actor_ms,
                           policy_version=len(loads)))
end = time.perf_counter() - t0; end_wall = time.time()
if learner is not None and learner.poll() is None:
    learner.wait(timeout=3600)
lr = []
for f in sorted(OUT.glob('learner_*.json')):
    d = json.load(open(f)); lr.append({k: d.get(k) for k in ('config', 'block', 'unique_site_slots_in_update', 'update_call_s', 'mandatory_s', 'diagnostic_s',
                                                             'publish_s', 'total_update_s', 'epochs_run', 'accepted', 'peak_gpu_MiB', 'actor_sha256')})
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None
arrived = int(end / slot_s) + 1
outstanding = arrived - 1 - last
lat = [s['latency_ms'] for s in served]; svc = [s['service_ms'] for s in served]; act = [s['actor_ms'] for s in served]
summ = lambda xs: dict(n=len(xs), p50=q(xs, .5), p95=q(xs, .95), p99=q(xs, .99), p999=(q(xs, .999) if len(xs) >= 1000 else None), max=max(xs) if xs else None)
res = dict(fast_grant=a.fast_grant, learner_prefetch=a.learner_prefetch, scheduler='X-C greedy, XCudaGraphGreedy (exact), ' + ('site-only report + freeze_fast NOSYNC' if a.fast_grant else 'shared report') + ', newest-first with stale drop', slot_ms=a.slot_ms,
           window_s=end, arrived=arrived, served=len(served), dropped_stale=dropped, outstanding_at_end=outstanding,
           served_within_0p5ms=sum(1 for x in lat if x <= 0.5), served_within_0p1ms=sum(1 for x in lat if x <= 0.1),
           deadline_misses_0p5ms=arrived - sum(1 for x in lat if x <= 0.5), miss_rate_0p5ms=1 - sum(1 for x in lat if x <= 0.5) / arrived,
           longest_miss_run_slots=arrived if not any(x <= 0.5 for x in lat) else None,
           latency_ms=summ(lat), service_ms=summ(svc), queue_ms=summ([s['queue_ms'] for s in served]), actor_ms_per_slot=summ(act),
           weight_loads=loads, learner=lr, learner_config=dict(config=a.learner_config, block=a.learner_block, runs=a.learner_runs),
           learner_updates_completed_in_window=sum(1 for l in loads if l['wall'] <= end_wall), no_learner=a.no_learner,
           gpu=torch.cuda.get_device_name(0))
(OUT / 'concurrent2.json').write_text(json.dumps(dict(summary=res, served=served), indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ('weight_loads',)}, default=str))
