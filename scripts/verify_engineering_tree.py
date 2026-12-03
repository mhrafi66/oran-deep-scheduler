"""Verify the packaged tree, and optionally the exact v2 archive before/after delta."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def digest(data):return hashlib.sha256(data).hexdigest()


def hashes(root):
    return {p.relative_to(root).as_posix():digest(p.read_bytes()) for p in root.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'
            and '.pytest_cache' not in p.parts and '.git' not in p.parts}


def verify_delta(path, prefix, expected_archive, expected_delta, current):
    if digest(path.read_bytes()) != expected_archive:
        raise SystemExit(f'Input archive SHA-256 mismatch: {path.name}')
    with zipfile.ZipFile(path) as z:
        old = {n[len(prefix):]:digest(z.read(n)) for n in z.namelist()
               if n.startswith(prefix) and not n.endswith('/') and '__pycache__' not in n.split('/')
               and not n.endswith('.pyc') and '.pytest_cache' not in n.split('/')}
    delta = {k:dict(before=old.get(k),after=current.get(k)) for k in sorted(old.keys() | current.keys())
             if old.get(k) != current.get(k)}
    if not old or delta != expected_delta:
        raise SystemExit(f'Before/after manifest mismatch: {path.name}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-zip',type=Path)
    ap.add_argument('--merged-zip',type=Path)
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    spec=json.loads((root.parent/'MANIFEST.json').read_text())
    current=hashes(root)
    if current!=spec['tree']:
        keys=sorted(k for k in current.keys()|spec['tree'].keys() if current.get(k)!=spec['tree'].get(k))
        raise SystemExit(f'Packaged source mismatch: {keys}')
    if args.baseline_zip:
        verify_delta(args.baseline_zip, spec['baseline_prefix'], spec['baseline_zip_sha256'],
                     spec['changed_files'], current)
    if args.merged_zip:
        verify_delta(args.merged_zip, spec['merged_prefix'], spec['merged_zip_sha256'],
                     spec['repair_delta'], current)
    import sys
    sys.path.insert(0,str(root / "src"))
    from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
    if source_fingerprint(root) != spec['source_sha256']:
        raise SystemExit('Executable fingerprint mismatch')
    evidence=hashes(root.parent/'evidence')
    if evidence!=spec['evidence']:raise SystemExit('Evidence hash mismatch')
    print(f"Verified {len(current)} tree files, {len(spec['changed_files'])} changed/added paths, {len(evidence)} evidence files")


if __name__=='__main__':main()
