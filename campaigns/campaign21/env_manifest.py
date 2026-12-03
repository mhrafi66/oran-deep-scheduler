#!/usr/bin/env python3
"""Fresh-process environment manifest for one campaign segment: GPU, driver, CUDA, torch, Sionna, source fingerprint,
config sha256, resolved module paths, the resolved config's active cells. --compare REF exits 3 on any hardware/runtime
mismatch with the campaign's first manifest (never resume across GPU models, drivers or library versions)."""
import argparse, hashlib, json, os, socket, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--config', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--compare'); a = ap.parse_args()
src = Path(a.source).resolve(); sys.path[:0] = [str(src / 'src'), str(src / 'scripts'), str(src)]
import torch
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
import oran_scheduler
cfg_p = Path(a.config).resolve(); cfg = json.loads(cfg_p.read_text())
smi = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
try:
    import importlib.metadata as md; sionna = md.version('sionna')
except Exception as e: sionna = f'unavailable: {e}'
temporal = cfg.get('temporal', {})
m = dict(host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'), gpu_name=torch.cuda.get_device_name(0), gpu_smi=smi,
         driver=smi.split(',')[2].strip() if smi.count(',') >= 2 else None, cuda=torch.version.cuda, torch=torch.__version__,
         cudnn=torch.backends.cudnn.version(), sionna=sionna, python=sys.version.split()[0],
         source=str(src), source_sha256=source_fingerprint(src), oran_scheduler_module=oran_scheduler.__file__,
         config=str(cfg_p), config_sha256=hashlib.sha256(cfg_p.read_bytes()).hexdigest(),
         active_cells=temporal.get('active_cells', cfg.get('active_cells')), users=temporal.get('users'), prbs=temporal.get('prbs'),
         env={k: v for k, v in os.environ.items() if k.startswith('ORAN_') or k in ('CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED', 'OMP_NUM_THREADS')})
assert str(src) in m['oran_scheduler_module'], f"imported oran_scheduler from {m['oran_scheduler_module']}, not {src}"
if m['active_cells'] != 21: raise SystemExit(f"RESOLVED CONFIG HAS {m['active_cells']} ACTIVE CELLS, NOT 21")
Path(a.out).write_text(json.dumps(m, indent=1)); print(json.dumps(m))
if a.compare:
    ref = json.loads(Path(a.compare).read_text())
    keys = ('gpu_name', 'driver', 'cuda', 'torch', 'cudnn', 'sionna', 'source_sha256', 'config_sha256', 'env')
    bad = {k: (ref.get(k), m.get(k)) for k in keys if ref.get(k) != m.get(k)}
    if bad: print('HARDWARE/RUNTIME MISMATCH vs campaign manifest:', json.dumps(bad)); sys.exit(3)
