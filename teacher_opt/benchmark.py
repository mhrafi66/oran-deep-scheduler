#!/usr/bin/env python3
"""Same-node benchmark of MU PF teacher-label generation: reference vs exact eager vs exact CUDA-graph (Task G).

Training geometry (15 active cells x 40 UEs x 18 PRBs) teacher-forced world; at each measured TTI all implementations
run on the SAME world state with repetitions (end-to-end teacher_actions call; graph capture is INCLUDED in the first
graph call, reported separately as first-call time). Also: labels/stats parity at this scale, peak GPU memory, process CPU
time, torch.profiler sync/kernel counts on one TTI, and per-evaluation latency. Sionna stepping is outside all timers.
"""
import argparse, json, os, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='R'); ap.add_argument('--cells', type=int, default=15); ap.add_argument('--ttis', type=int, default=5)
ap.add_argument('--seed', type=int, default=73400001); ap.add_argument('--reps-ref', type=int, default=2)
ap.add_argument('--reps-fast', type=int, default=3); ap.add_argument('--profile-tti', type=int, default=1)
a = ap.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
torch.use_deterministic_algorithms(True)
from torch.profiler import profile, ProfilerActivity
from oran_scheduler.rl.portfolio.rwt import teacher as TM, teacher_fast as TF
IMPLS = dict(reference=TM.teacher_actions, eager=TF.teacher_actions_fast, graph=TF.teacher_actions_graph)
p = H.protocol(active_cells=a.cells)
t0 = time.time(); world = H.make_world(p, a.seed); init_s = time.time() - t0
actor = H.load_actor(a.arch)
rows, prof = [], {}
first_graph_call = None
for t in range(min(a.ttis, p.total)):
    row = dict(tti=t, impl={})
    ref_rec = None
    for name, fn in IMPLS.items():
        reps = a.reps_ref if name == 'reference' else a.reps_fast
        times, cpu = [], []
        torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        for k in range(reps):
            torch.cuda.synchronize(); c0 = time.process_time(); t1 = time.perf_counter()
            with torch.no_grad():
                lab, st = fn(world, a.arch, mu=True)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t1); cpu.append(time.process_time() - c0)
            if name == 'graph' and first_graph_call is None:
                first_graph_call = dict(tti=t, seconds=times[-1], graphs=len(TF._BANKS[torch.device('cuda:0')].graphs)
                                        if TF._BANKS else None)
        rec = (H.labels_record(lab), st)
        if name == 'reference':
            ref_rec, ref_lab = rec, lab
        row['impl'][name] = dict(seconds=times, cpu_seconds=cpu, evaluations=st['reported_group_evaluations'],
                                 peak_gpu_mem_above_base_bytes=torch.cuda.max_memory_allocated() - base,
                                 labels_equal_reference=H.same_labels(ref_rec[0], rec[0]) and ref_rec[1] == rec[1])
    if t == a.profile_tti:
        for name, fn in IMPLS.items():
            with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as tp:
                fn(world, a.arch, mu=True); torch.cuda.synchronize()
            c = Counter(e.name for e in tp.events())
            prof[name] = dict(kernel_launches=c['cudaLaunchKernel'], graph_launches=c['cudaGraphLaunch'],
                              stream_syncs=c['cudaStreamSynchronize'] + c['cudaEventSynchronize'], memcpy=c['cudaMemcpyAsync'],
                              aten_item=c['aten::item'], aten_nonzero=c['aten::nonzero'],
                              evaluations=row['impl'][name]['evaluations'])
            del tp, c
            import gc; gc.collect()
    rows.append(row)
    ev = row['impl']['reference']['evaluations']
    print(f"t={t} evals={ev} " + ' '.join(f"{n}={min(v['seconds']):.2f}s(eq={v['labels_equal_reference']})" for n, v in row['impl'].items()), flush=True)
    with torch.no_grad():
        world.policy_step(a.arch, actor, greedy=False, forced_actions=ref_lab)
out = dict(arch=a.arch, cells=a.cells, users=40, seed=a.seed, gpu=torch.cuda.get_device_name(0), world_init_s=init_s,
           rows=rows, torch_profiler=prof, first_graph_call=first_graph_call,
           graph_shapes_captured=len(TF._BANKS[torch.device('cuda:0')].graphs) if TF._BANKS else 0)
(H.OUT / f'benchmark_{a.arch}_c{a.cells}.json').write_text(json.dumps(out, indent=1))
print(json.dumps(dict(prof=prof, first_graph_call=first_graph_call)))
