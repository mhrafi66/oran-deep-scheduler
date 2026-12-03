#!/usr/bin/env python3
"""PHY/packet breakdown of world.policy_step at 15 cells x 40 UEs (R actor, sampled), with CIR cache analysis.

Per TTI: wall time split into TemporalRadio._cir (Sionna channel generation), frequency (CIR->OFDM),
publish (CSI report incl. measurement noise / SVD), ChannelSlice.read (decoding-side channel reads),
actor forward, and the rest (packets/HARQ/interference bookkeeping). CIR cache: calls, hits, generations,
REGENERATIONS of keys generated before (with reuse distance in generations), bytes per entry.
--capacity N sets the CIR cache capacity (opt-in ORAN_RT_CIR_CACHE semantics) for an exactness/timing comparison;
--dump writes per-TTI trajectory/report digests + RNG for cross-run comparison.
"""
import argparse, hashlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'ORAN_RWT_Teacher_Optimization/teacher_opt'))
ap = argparse.ArgumentParser()
ap.add_argument('--ttis', type=int, default=6); ap.add_argument('--seed', type=int, default=73500001)
ap.add_argument('--capacity', type=int, default=12); ap.add_argument('--tag', default='')
ap.add_argument('--arch', default='R')
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['ORAN_RT_CIR_CACHE'] = str(a.capacity)
import torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
import harness as H
from oran_scheduler.simulator import phase4_temporal_radio as TR
from oran_scheduler.utils.physical_rng import capture_rng

T = defaultdict(float); N = defaultdict(int)
gen_log = {}; gen_count = [0]; regen = []; hits = [0]; entry_bytes = []


def sync():
    torch.cuda.synchronize()


def wrap(cls, name, label):
    fn = getattr(cls, name)

    def w(*args, **kw):
        sync(); t0 = time.perf_counter()
        try:
            return fn(*args, **kw)
        finally:
            sync(); T[label] += time.perf_counter() - t0; N[label] += 1
    setattr(cls, name, w)


_cir = TR.TemporalRadio._cir


def cir(self, u, t, *, dense=False):
    key = (u, t)
    hit = (not dense) and key in self.cache
    sync(); t0 = time.perf_counter()
    out = _cir(self, u, t, dense=dense)
    sync(); dt = time.perf_counter() - t0
    if hit:
        hits[0] += 1; T['cir_hit'] += dt
    else:
        T['cir_generate'] += dt; N['cir_generate'] += 1
        if key in gen_log:
            regen.append(gen_count[0] - gen_log[key])
        gen_log[key] = gen_count[0]; gen_count[0] += 1
        if len(entry_bytes) < 3:
            entry_bytes.append(sum(x.numel() * x.element_size() for x in out))
    N['cir_calls'] += 1
    return out


TR.TemporalRadio._cir = cir
wrap(TR.TemporalRadio, 'publish', 'publish(CSI report)')
wrap(TR.ChannelSlice, 'read', 'ChannelSlice.read(decode-side)')
p = H.protocol(active_cells=15)
t0 = time.perf_counter(); world = H.make_world(p, a.seed); init_s = time.perf_counter() - t0
from oran_scheduler.rl.portfolio.rwt.cir_cache import install; install(world)   # same hook collect() uses
actor = H.load_actor(a.arch)
# time the actor forward separately
_fwd = type(actor).forward


def fwd(self, *x, **k):
    sync(); t0 = time.perf_counter()
    try:
        return _fwd(self, *x, **k)
    finally:
        sync(); T['actor_forward'] += time.perf_counter() - t0; N['actor_forward'] += 1


type(actor).forward = fwd
rows, digests = [], []
for t in range(a.ttis):
    T.clear(); N.clear(); h0, g0, r0 = hits[0], gen_count[0], len(regen)
    torch.cuda.reset_peak_memory_stats(); sync(); t1 = time.perf_counter()
    with torch.no_grad():
        tr, dec, snaps = world.policy_step(a.arch, actor, greedy=False)
    sync(); wall = time.perf_counter() - t1
    acc = sum(T[k] for k in ('cir_generate', 'cir_hit')) + T['publish(CSI report)'] + T['ChannelSlice.read(decode-side)']
    rows.append(dict(tti=t, wall=wall, stages=dict(T), counts=dict(N), cir_hits=hits[0] - h0, cir_generations=gen_count[0] - g0,
                     cir_regenerations=len(regen) - r0, cache_len=len(world.radio.cache),
                     peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2**20))
    rep = world.radio.report
    hd = hashlib.sha256()
    for x in (rep.csi_snapshot, rep.effective_channels, world.radio.rates, world.radio.valid):
        hd.update(x.detach().cpu().contiguous().numpy().tobytes())
    hd.update(repr(dec).encode()); hd.update(repr(tr).encode()[:100000])
    digests.append(hd.hexdigest())
    print(f"t={t} wall={wall:.2f}s cir_gen={rows[-1]['cir_generations']} regen={rows[-1]['cir_regenerations']} hits={rows[-1]['cir_hits']} "
          f"cir={T['cir_generate']:.2f}s publish={T['publish(CSI report)']:.2f}s read={T['ChannelSlice.read(decode-side)']:.2f}s actor={T['actor_forward']:.2f}s", flush=True)
rng = capture_rng()
rng_digest = hashlib.sha256(repr([(k, (v.cpu().numpy().tobytes() if isinstance(v, torch.Tensor) else repr(v))) for k, v in sorted(rng.items())] if isinstance(rng, dict) else repr(rng)).encode()).hexdigest()
import statistics as S
out = dict(arch=a.arch, capacity=a.capacity, seed=a.seed, world_init_s=init_s, rows=rows, digests=digests, rng_digest=rng_digest,
           cir_entry_bytes=entry_bytes, regeneration_reuse_distance=dict(count=len(regen), median=S.median(regen) if regen else None,
           min=min(regen) if regen else None, max=max(regen) if regen else None))
(ROOT / 'e2e_opt/results' / f'phy_profile_{a.arch}_cap{a.capacity}{a.tag}.json').write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(dict(regen=out['regeneration_reuse_distance'], entry_bytes=entry_bytes, rng=rng_digest[:16])))
