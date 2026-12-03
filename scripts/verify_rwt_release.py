#!/usr/bin/env python3
"""Verify every release file and original-source preservation, without Torch."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
for row in (ROOT/'SHA256SUMS').read_text().splitlines():
    expected,name=row.split('  ',1)
    p=ROOT/name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Manifest mismatch: {name}')
expected=(ROOT/'RWT_SOURCE_SHA256').read_text().strip()
if source_fingerprint(ROOT)!=expected:raise SystemExit('Source fingerprint mismatch')
old=json.loads((ROOT/'rwt_release/original_files.json').read_text())
changed=[n for n,h in old.items() if not (ROOT/n).exists() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
if changed!=['src/oran_scheduler/rl/portfolio/world_policy.py']:raise SystemExit(f'Unexpected original modifications: {changed}')
print(json.dumps(dict(verified=True,source_sha256=expected,modified_original_files=changed)))
