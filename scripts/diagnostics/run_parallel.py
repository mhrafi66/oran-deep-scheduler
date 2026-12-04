"""Run a batch of simulator experiments in parallel, sized to the node.

Each experiment is one process (the simulator is mostly single-threaded
Python driving the GPU), so the number of concurrent runs is limited by
the CPU cores this job may use and by GPU memory. Both are read at start,
which lets the same batch file use a 4-core 11 GB node or a 16-core 80 GB
node without edits.

Each run also gets an equal share of the CPU threads (OMP/MKL and PyTorch
intra-op threads = cores // concurrent runs). By default every PyTorch
process starts one thread per core; with several runs on one node the
threads fight each other and small CPU tensor ops become ~250x slower
(measured 2026-12-04 on notch371: 155 ms with 16 threads vs 0.6 ms with 2).

Batch file: JSON list of objects ``{"name": ..., "env": {...}, "args": [...]}``.
``args`` defaults to the link diagnostic on 21 cells, one cohort.

Usage::

    python run_parallel.py batch.json out_dir [--gb-per-run 5] [--max-runs N]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def node_capacity(gb_per_run: float) -> tuple[int, int]:
    cores = len(os.sched_getaffinity(0))
    gpu_runs = cores
    try:
        import torch
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            gpu_runs = max(1, int(free / 2**30 // gb_per_run))
    except Exception:  # torch missing or no driver: CPU limit only
        pass
    return cores, gpu_runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('batch')
    ap.add_argument('out_dir')
    ap.add_argument('--gb-per-run', type=float, default=5.0, help='GPU memory budget per run')
    ap.add_argument('--max-runs', type=int, default=0, help='upper bound on concurrent runs (0 = node limit)')
    opts = ap.parse_args()

    jobs = json.loads(Path(opts.batch).read_text())
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cores, gpu_runs = node_capacity(opts.gb_per_run)
    width = min(cores, gpu_runs, opts.max_runs or 10**6, len(jobs))
    threads = max(1, min(4, cores // max(1, width)))
    print(f'{len(jobs)} runs, {width} at a time (cores {cores}, GPU room for {gpu_runs}), '
          f'{threads} CPU threads each', flush=True)

    pending, running, done = list(jobs), {}, []
    while pending or running:
        while pending and len(running) < width:
            job = pending.pop(0)
            name = job['name']
            args = job.get('args') or [str(HERE / 'link_fidelity_diag.py'), str(REPO), '21', '1',
                                       str(out / f'{name}.json')]
            env = dict(os.environ, **{k: str(v) for k, v in job.get('env', {}).items()})
            env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
            for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                env.setdefault(var, str(threads))
            log = open(out / f'{name}.log', 'w')
            running[name] = (subprocess.Popen([sys.executable, '-W', 'ignore', *args], env=env,
                                              stdout=log, stderr=subprocess.STDOUT, cwd=REPO),
                             time.time(), log)
            print(f'start {name}', flush=True)
        time.sleep(5)
        for name, (proc, started, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                done.append((name, proc.returncode, time.time() - started))
                print(f'done  {name} rc={proc.returncode} {time.time() - started:.0f}s', flush=True)
                del running[name]
    failed = [n for n, rc, _ in done if rc]
    print('all finished' + (f'; FAILED: {failed}' if failed else ''), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
