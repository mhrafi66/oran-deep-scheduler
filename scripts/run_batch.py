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
(we measured 155 ms with 16 threads vs 0.6 ms with 2 for the same op).

When more than one run shares the GPU, an NVIDIA MPS daemon is started for
the batch (private pipe directory, stopped at the end). Without MPS the GPU
time-slices between processes, so their many small kernels never overlap;
with MPS they run concurrently. Measured on an RTX 2080 Ti with
two 21-cell worlds: 15.5 -> 11.0 s per TTI each, identical results. If the
daemon cannot start (no binary, exclusive compute mode), runs proceed
without it. ``--mps off`` disables it.

Batch file: a JSON list of runs, each ``{"name": ..., "config": ..., "env": {...}}``. A run executes
``scripts/run_sim.py <config> --out <out_dir>/<name>.json`` with the settings in ``env`` on top of the
config (environment variables use the upper-case setting names of docs/configuration.md). ``config``
is optional (defaults apply), and ``"args": [...]`` replaces the whole command if you need something else.
Example: ``examples/batch_xr_load.json``.

Usage::

    python run_batch.py batch.json out_dir [--gb-per-run 7] [--max-runs N] [--mps auto|on|off]
"""
import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _config_path(name: str) -> str:
    """A config path as written in the batch file: relative to where you are, else to the repository."""
    path = Path(name)
    return str(path.resolve() if path.exists() else REPO / path)


def free_gpu_gib() -> float | None:
    """Free memory of the first visible GPU, without creating a CUDA context here."""
    first = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    cmd = ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits']
    if first:
        cmd[1:1] = ['-i', first]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout
        return float(out.split()[0]) / 1024
    except Exception:  # no driver / no GPU: CPU limit only
        return None


def node_capacity(gb_per_run: float) -> tuple[int, int]:
    cores = len(os.sched_getaffinity(0))
    free = free_gpu_gib()
    gpu_runs = cores if free is None else max(1, int(free // gb_per_run))
    return cores, gpu_runs


def start_mps() -> dict | None:
    """Start a private MPS daemon; return the env its clients need, or None."""
    if shutil.which('nvidia-cuda-mps-control') is None:
        return None
    tag = os.environ.get('SLURM_JOB_ID') or str(os.getpid())
    root = Path('/tmp') / f'mps_{getpass.getuser()}_{tag}'
    env = {'CUDA_MPS_PIPE_DIRECTORY': str(root / 'pipe'), 'CUDA_MPS_LOG_DIRECTORY': str(root / 'log')}
    for d in env.values():
        Path(d).mkdir(parents=True, exist_ok=True)
    full = dict(os.environ, **env)
    probe = subprocess.run(['nvidia-cuda-mps-control'], input='get_server_list\n', env=full,
                           capture_output=True, text=True, timeout=30)
    if probe.returncode != 0:     # no daemon on this pipe yet
        if subprocess.run(['nvidia-cuda-mps-control', '-d'], env=full, timeout=30).returncode != 0:
            return None
    return env


def stop_mps(env: dict) -> None:
    subprocess.run(['nvidia-cuda-mps-control'], input='quit\n', env=dict(os.environ, **env),
                   capture_output=True, text=True, timeout=60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('batch')
    ap.add_argument('out_dir')
    ap.add_argument('--gb-per-run', type=float, default=7.0,
                    help='GPU memory budget per run (a 21-cell x 20-UE run peaks near 6.7 GB)')
    ap.add_argument('--max-runs', type=int, default=0, help='upper bound on concurrent runs (0 = node limit)')
    ap.add_argument('--mps', choices=('auto', 'on', 'off'), default='auto',
                    help='NVIDIA MPS for runs sharing the GPU (auto = when more than one run at a time)')
    opts = ap.parse_args()

    jobs = json.loads(Path(opts.batch).read_text())
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cores, gpu_runs = node_capacity(opts.gb_per_run)
    width = min(cores, gpu_runs, opts.max_runs or 10**6, len(jobs))
    threads = max(1, min(4, cores // max(1, width)))
    mps = None
    if opts.mps == 'on' or (opts.mps == 'auto' and width > 1 and free_gpu_gib() is not None):
        mps = start_mps()
    print(f'{len(jobs)} runs, {width} at a time (cores {cores}, GPU room for {gpu_runs}), '
          f'{threads} CPU threads each, MPS {"on" if mps else "off"}', flush=True)

    pending, running, done = list(jobs), {}, []
    while pending or running:
        while pending and len(running) < width:
            job = pending.pop(0)
            name = job['name']
            args = job.get('args') or [str(HERE / 'run_sim.py'), *([_config_path(job['config'])] if job.get('config') else []),
                                       '--out', str(out / f'{name}.json')]
            env = dict(os.environ, **{k: str(v) for k, v in job.get('env', {}).items()})
            env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
            if mps:
                env.update(mps)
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
    if mps:
        stop_mps(mps)
    failed = [n for n, rc, _ in done if rc]
    print('all finished' + (f'; FAILED: {failed}' if failed else ''), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
