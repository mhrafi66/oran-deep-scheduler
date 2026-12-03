#!/usr/bin/env python3
"""Profile the ORIGINAL MU PF teacher on a bounded teacher-forced world (Task B).

For each TTI: (1) time teacher_actions(world, arch, mu=True) with CUDA sync brackets; (2) on selected TTIs collect a
cProfile of that call and a torch.profiler count of CUDA syncs/kernel launches/memcpy; (3) step the world
teacher-forced with the architecture's real actor (exactly as rwt/collection.collect). Sionna stepping is outside every
teacher timer. Writes results/profile_reference_<arch>_<tag>.json and a cProfile text table.
"""
import argparse, cProfile, io, json, os, pstats, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='R'); ap.add_argument('--cells', type=int, default=3); ap.add_argument('--ttis', type=int, default=4)
ap.add_argument('--seed', type=int, default=73100001); ap.add_argument('--tag', default='small')
ap.add_argument('--impl', default='reference', choices=['reference', 'optimized'])
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from torch.profiler import profile, ProfilerActivity
import oran_scheduler
from oran_scheduler.rl.portfolio.rwt import teacher as TM
assert Path(oran_scheduler.__file__).resolve().parents[1] == (H.WORK / 'src').resolve()
fn = TM.teacher_actions
if a.impl == 'optimized':
    from oran_scheduler.rl.portfolio.rwt import teacher_fast as TF
    fn = TF.teacher_actions_fast
p = H.protocol(active_cells=a.cells)
world = H.make_world(p, a.seed)
actor = H.load_actor(a.arch)
rows, prof_text, counts = [], '', None
for t in range(min(a.ttis, p.total)):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    if t == 1:
        pr = cProfile.Profile(); pr.enable()
    with torch.no_grad():
        labels, stats = fn(world, a.arch, mu=True)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    if t == 1:
        pr.disable(); s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(35); prof_text = s.getvalue()
    if t == 2:
        with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as tp:
            fn(world, a.arch, mu=True); torch.cuda.synchronize()
        names = Counter(e.name for e in tp.events())
        counts = dict(kernel_launches=names['cudaLaunchKernel'], stream_syncs=names['cudaStreamSynchronize'],
                      memcpy=names['cudaMemcpyAsync'], aten_item=names['aten::item'], aten_nonzero=names['aten::nonzero'],
                      aten_ops=sum(v for k, v in names.items() if k.startswith('aten::')), evaluations=stats['reported_group_evaluations'])
    rows.append(dict(tti=t, teacher_seconds=dt, evaluations=stats['reported_group_evaluations'],
                     retries=sum(len(world.net.states[c].retry_reservations) for c in range(p.active_cells))))
    print(f"t={t} teacher {dt:.2f}s evaluations={stats['reported_group_evaluations']} ({1e3*dt/max(1,stats['reported_group_evaluations']):.2f} ms/eval)", flush=True)
    with torch.no_grad():
        world.policy_step(a.arch, actor, greedy=False, forced_actions=labels)
out = dict(arch=a.arch, impl=a.impl, cells=a.cells, seed=a.seed, rows=rows, torch_profiler_tti2=counts,
           total_teacher_seconds=sum(r['teacher_seconds'] for r in rows), total_evaluations=sum(r['evaluations'] for r in rows))
(H.OUT / f'profile_{a.impl}_{a.arch}_{a.tag}.json').write_text(json.dumps(out, indent=1))
(H.OUT / f'cprofile_{a.impl}_{a.arch}_{a.tag}.txt').write_text(prof_text)
print(json.dumps({k: v for k, v in out.items() if k != 'rows'}))
print(prof_text[:6000])
