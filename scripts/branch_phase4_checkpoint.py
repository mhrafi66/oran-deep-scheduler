"""Continue two copies of one immutable cohort-1 snapshot in fresh interpreters."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--parent', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--device', choices=('cpu','cuda:0'), default='cuda:0')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    import torch
    parent_sha = sha(args.parent)
    saved = torch.load(args.parent, map_location='cpu', weights_only=True)
    if saved.get('next_cohort') != 1 or saved.get('schema') != 'phase4-cohort-checkpoint-v3':
        raise ValueError('Branch requires a v3 cohort-1 boundary')
    del saved
    scripts = Path(__file__).resolve().parent
    branches = [args.out/name for name in ('a','b')]
    metadata = dict(parent_sha256=parent_sha, start=1, target=2, device=args.device,
                    passed=False, copied_sha256=[])
    evidence = args.out/'branch.json'
    try:
        for dest in branches:
            dest.mkdir()
            checkpoint = dest/'checkpoint.pt'
            shutil.copyfile(args.parent, checkpoint)
            checksum = sha(checkpoint)
            metadata['copied_sha256'].append(checksum)
            if checksum != parent_sha:
                raise ValueError('Parent copy changed')
            cmd = [sys.executable, str(scripts/'run_phase4_integrated.py'), '--config', str(args.config),
                   '--run-dir', str(dest), '--resume', '--cohorts', '2', '--device', args.device]
            if args.calibration:
                cmd.extend(['--calibration',str(args.calibration)])
            with (dest/'continuation.log').open('x') as f:
                subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
        with (args.out/'comparison.json').open('x') as f:
            subprocess.run([sys.executable,str(scripts/'check_phase4_exact_state.py'),
                '--continuous',str(branches[0]/'checkpoint.pt'),'--resumed',str(branches[1]/'checkpoint.pt'),
                '--expected-cohorts','2'], stdout=f, check=True)
        metadata['passed'] = True
    finally:
        metadata['parent_after_sha256'] = sha(args.parent)
        if metadata['parent_after_sha256'] != parent_sha:
            metadata['passed'] = False
        evidence.write_text(json.dumps(metadata,indent=2)+'\n')
    if not metadata['passed']:
        raise RuntimeError('Parent checkpoint changed during verification')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
