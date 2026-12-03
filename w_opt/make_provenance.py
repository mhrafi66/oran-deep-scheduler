#!/usr/bin/env python3
"""Integrity audit + SHA256 inventory + complete patch (vs the frozen tree) + clean-apply verification."""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
HOME = Path.home(); WORK = HOME / 'ORAN_W_Training_Optimization'; FROZEN = HOME / 'ORAN_RWT_15Cell_LongRun_20261119'
PROV = WORK / 'w_opt/provenance'
SCRATCH = Path('/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


sys.path.insert(0, str(WORK / 'src'))
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint

audit = {}
before = {l.split(None, 1)[1].strip().removeprefix('./'): l.split()[0] for l in (PROV / 'frozen_before.sha256').read_text().splitlines() if l.strip()}
after = {str(p.relative_to(FROZEN)): sha(p) for p in FROZEN.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts}
audit['frozen_source_unchanged'] = before == after
audit['frozen_changed'] = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))[:20]
audit['checkpoints'] = {}
for line in (PROV / 'checkpoint_before.sha256').read_text().splitlines():
    d, p = line.split(None, 1); audit['checkpoints'][p.strip()] = dict(before=d, after=sha(p.strip()), unchanged=d == sha(p.strip()))
audit['fingerprints'] = dict(frozen=source_fingerprint(FROZEN), teacher_parent=source_fingerprint(HOME / 'ORAN_RWT_Teacher_Optimization'),
                             this_tree=source_fingerprint(WORK), RWT_SOURCE_SHA256_file=(WORK / 'RWT_SOURCE_SHA256').read_text().strip())
files = []
for p in sorted(WORK.rglob('*')):
    if not p.is_file() or {'__pycache__', '.pytest_cache', 'results', 'provenance', 'runs'} & set(p.parts):
        continue
    rel = p.relative_to(WORK)
    if len(rel.parts) == 1 and (rel.name.startswith(('RWT_TEACHER', 'RWT_TRAINING', 'RT_', 'W_TRAINING'))):
        continue                                   # reports, not source
    if rel.parts[0] in ('teacher_opt', 'w_opt') and p.suffix not in ('.py', '.sh'):
        continue
    files.append(str(rel))
changed = [f for f in files if (FROZEN / f).exists() and sha(FROZEN / f) != sha(WORK / f)]
new = [f for f in files if not (FROZEN / f).exists()]
lines = ['# W training optimization: source and checkpoint integrity', f'# frozen: {FROZEN}', f'# working: {WORK}']
lines += [f'# fingerprint {k}: {v}' for k, v in audit['fingerprints'].items()]
lines += [f'# checkpoint {v["after"]} {k} unchanged={v["unchanged"]}' for k, v in audit['checkpoints'].items()]
lines.append('# status original_sha256 optimized_sha256 path')
for f in files:
    o = sha(FROZEN / f) if (FROZEN / f).exists() else '-' * 64
    lines.append(f"{'NEW' if o.startswith('-') else ('MODIFIED' if o != sha(WORK / f) else 'same'):8s} {o} {sha(WORK / f)} {f}")
lines.append(f'# modified={changed}'); lines.append(f'# new={new}')
(WORK / 'W_TRAINING_SOURCE_SHA256.txt').write_text('\n'.join(lines) + '\n')
chunks = [subprocess.run(['diff', '-u', '--label', f'a/{f}', '--label', f'b/{f}', str(FROZEN / f) if (FROZEN / f).exists() else '/dev/null',
                          str(WORK / f)], capture_output=True, text=True).stdout for f in changed + new]
(WORK / 'W_TRAINING_PATCH.diff').write_text(''.join(chunks))
sc = SCRATCH / 'w_patched_frozen'
shutil.rmtree(sc, ignore_errors=True)
shutil.copytree(FROZEN, sc, ignore=shutil.ignore_patterns('__pycache__', '.git'))
r = subprocess.run(['patch', '-p1', '--batch', '--forward', '-i', str(WORK / 'W_TRAINING_PATCH.diff')], cwd=sc, capture_output=True, text=True)
mism = [f for f in files if not (sc / f).exists() or sha(sc / f) != sha(WORK / f)]
audit.update(patch_apply_returncode=r.returncode, patch_reproduces_working_files=r.returncode == 0 and not mism, patch_mismatches=mism,
             patch_modified=changed, patch_new=new, scratch_copy=str(sc), scratch_fingerprint=source_fingerprint(sc))
(PROV / 'immutability_audit.json').write_text(json.dumps(audit, indent=1))
print(json.dumps({k: v for k, v in audit.items() if k != 'checkpoints'}, indent=1))
print('checkpoints unchanged:', all(v['unchanged'] for v in audit['checkpoints'].values()))
