#!/usr/bin/env python3
"""Integrity audit, SHA256 inventory, complete patch and clean-apply verification for the R/W/T teacher optimization."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

PROV = H.WORK / 'teacher_opt/provenance'


def tree(root):
    return {str(p.relative_to(root)): H.sha256_file(p) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts}


def sums(f):
    return {l.split(None, 1)[1].strip().removeprefix('./'): l.split()[0] for l in f.read_text().splitlines() if l.strip()}


audit = {}
before = sums(PROV / 'frozen_source_before.sha256'); after = tree(H.FROZEN)
after = {k: v for k, v in after.items() if not k.startswith('.git/')}
audit['frozen_source_unchanged'] = before == after
audit['frozen_changed_or_new'] = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
ck = {}
for line in (PROV / 'checkpoints_before.sha256').read_text().splitlines():
    dg, path = line.split(None, 1); ck[path.strip()] = (dg, H.sha256_file(path.strip()))
audit['checkpoints'] = {p: dict(before=b, after=a, unchanged=a == b) for p, (b, a) in ck.items()}
for d in ('ORAN_R_Inference_Optimization', 'ORAN_W_Inference_Optimization', 'ORAN_S_Inference_Optimization',
          'ORAN_T_Inference_Optimization', 'ORAN_X_Inference_Optimization'):
    audit[f'{d}_unchanged'] = sums(PROV / f'{d}_before.sha256') == tree(H.HOME / d)
files = []
for p in sorted(H.WORK.rglob('*')):
    if not p.is_file() or {'__pycache__', '.pytest_cache', 'results', 'provenance'} & set(p.parts):
        continue
    rel = p.relative_to(H.WORK)
    if len(rel.parts) == 1 and rel.name.startswith('RWT_'):
        continue
    if rel.parts[0] == 'teacher_opt' and p.suffix not in ('.py', '.sh'):
        continue
    files.append(str(rel))
changed = [f for f in files if (H.FROZEN / f).exists() and H.sha256_file(H.FROZEN / f) != H.sha256_file(H.WORK / f)]
new = [f for f in files if not (H.FROZEN / f).exists()]
lines = ['# R/W/T PF teacher optimization: source and checkpoint integrity', f'# frozen: {H.FROZEN}', f'# working: {H.WORK}',
         '# checkpoints (sha256 before == after):']
lines += [f'#   {v["after"]}  {k}  unchanged={v["unchanged"]}' for k, v in audit['checkpoints'].items()]
lines.append('# status original_sha256 optimized_sha256 path')
for f in files:
    o = H.sha256_file(H.FROZEN / f) if (H.FROZEN / f).exists() else '-' * 64
    w = H.sha256_file(H.WORK / f)
    lines.append(f"{'NEW' if o.startswith('-') else ('MODIFIED' if o != w else 'same'):8s} {o} {w} {f}")
lines.append(f'# summary: {len(files)} files; modified={changed}; new={new}')
(H.WORK / 'RWT_TEACHER_SOURCE_SHA256.txt').write_text('\n'.join(lines) + '\n')
chunks = []
for f in changed + new:
    o = H.FROZEN / f
    chunks.append(subprocess.run(['diff', '-u', '--label', f'a/{f}', '--label', f'b/{f}', str(o) if o.exists() else '/dev/null',
                                  str(H.WORK / f)], capture_output=True, text=True).stdout)
(H.WORK / 'RWT_TEACHER_PATCH.diff').write_text(''.join(chunks))
with tempfile.TemporaryDirectory(dir='/tmp') as t:
    sc = Path(t) / 'f'; shutil.copytree(H.FROZEN, sc, ignore=shutil.ignore_patterns('__pycache__', '.git'))
    r = subprocess.run(['patch', '-p1', '--batch', '--forward', '-i', str(H.WORK / 'RWT_TEACHER_PATCH.diff')], cwd=sc,
                       capture_output=True, text=True)
    mism = [f for f in files if not (sc / f).exists() or H.sha256_file(sc / f) != H.sha256_file(H.WORK / f)]
    audit.update(patch_apply_returncode=r.returncode, patch_reproduces_working_files=r.returncode == 0 and not mism,
                 patch_mismatches=mism, patch_modified=changed, patch_new=new)
(PROV / 'immutability_audit.json').write_text(json.dumps(audit, indent=1))
print(json.dumps({k: v for k, v in audit.items() if k not in ('checkpoints',)}, indent=1))
print('checkpoints unchanged:', all(v['unchanged'] for v in audit['checkpoints'].values()))
