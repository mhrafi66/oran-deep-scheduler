"""Assemble ORAN_X_Credit_Repair.zip from the frozen checkout + evidence; verify fingerprint; deterministic zip."""
import hashlib, json, os, shutil, sys, zipfile
from pathlib import Path
FROZEN = Path('/home/claude/x2/frozen/oran-phase4-integrated'); RUN = Path('/home/claude/x2/runs')
OUT = Path('/home/claude/x2/ORAN_X_Credit_Repair.zip')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0, str(FROZEN / 'src'))
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint
for d in list(FROZEN.rglob('__pycache__')) + list(FROZEN.rglob('.pytest_cache')):
    shutil.rmtree(d, ignore_errors=True)
fp = source_fingerprint(FROZEN)
assert fp == (FROZEN / 'SOURCE_SHA256').read_text().strip(), 'frozen source changed after the ablation runs'
ev = FROZEN / 'x_repair2' / 'evidence'
abl = ev / 'ablations'
if abl.exists(): shutil.rmtree(abl)
abl.mkdir(parents=True)
for run in sorted((RUN / 'abl' / 'train').iterdir()):
    dst = abl / 'train' / run.name; dst.mkdir(parents=True)
    for f in ('results.json', 'replicate.json', 'runtime.json'):
        if (run / f).exists(): shutil.copy2(run / f, dst / f)
    (dst / 'checkpoint.sha256').write_text(sha(run / 'checkpoint.pt') + '\n')
shutil.copytree(RUN / 'abl' / 'eval', abl / 'eval', ignore=shutil.ignore_patterns('*.trace.jsonl.gz'))
for f in ('resume_check.json', 'resume_check_v2_blockbug.json'):
    if (RUN / 'abl' / 'resume' / f).exists(): (abl / 'resume').mkdir(exist_ok=True); shutil.copy2(RUN / 'abl' / 'resume' / f, abl / 'resume' / f)
for d in ('straight', 'interrupted'):
    p = RUN / 'abl' / 'resume' / d / 'results.json'
    if p.exists(): (abl / 'resume' / d).mkdir(parents=True, exist_ok=True); shutil.copy2(p, abl / 'resume' / d / 'results.json')
rc = RUN / 'abl' / 'resume_C'
if (rc / 'resume_check.json').exists():
    (abl / 'resume_C').mkdir(parents=True, exist_ok=True); shutil.copy2(rc / 'resume_check.json', abl / 'resume_C' / 'resume_check.json')
    for d in ('straight', 'interrupted'):
        (abl / 'resume_C' / d).mkdir(exist_ok=True); shutil.copy2(rc / d / 'results.json', abl / 'resume_C' / d / 'results.json')
shutil.copytree(RUN / 'abl' / 'logs', abl / 'logs')
for f in ('arms.json', 'w1.log', 'w2.log', 'w3.log', 'w4.log', 'w5.log'):
    if (RUN / 'abl' / f).exists(): shutil.copy2(RUN / 'abl' / f, abl / f)
summ = RUN / 'abl_summary'
if summ.exists():
    shutil.copytree(summ, ev / 'ablations_summary', dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.trace.jsonl.gz'))
for f in ('tests_portfolio.log', 'tests_portfolio.xml'):
    if (RUN / f).exists(): (ev / 'tests').mkdir(exist_ok=True); shutil.copy2(RUN / f, ev / 'tests' / f)
files = sorted(p for p in FROZEN.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt' and '__pycache__' not in p.parts)
(FROZEN / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(FROZEN).as_posix()}\n' for p in files))
assert source_fingerprint(FROZEN) == fp
if OUT.exists(): OUT.unlink()
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(p for p in FROZEN.rglob('*') if p.is_file() and '__pycache__' not in p.parts):
        info = zipfile.ZipInfo('oran-phase4-integrated/' + p.relative_to(FROZEN).as_posix(), date_time=(2026, 11, 22, 0, 0, 0))
        info.external_attr = ((0o755 if os.access(p, os.X_OK) else 0o644) << 16); info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, p.read_bytes())
print(json.dumps(dict(zip=str(OUT), sha256=sha(OUT), bytes=OUT.stat().st_size, source_sha256=fp, files=len(files) + 1)))
