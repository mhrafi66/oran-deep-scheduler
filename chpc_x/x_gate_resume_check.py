#!/usr/bin/env python3
"""Exact resume check for the evidence-gated X learner (mid-block interruption).

Run A: --cohorts N straight. Run B: --cohorts M (M inside a gate block, so its last checkpoint is the previous block
boundary), then resume to N in the same run directory (the partial block is recollected). N must be a block boundary.
Compares the final checkpoints field by field (learner modules, optimizers, version, RNG, reports) and every cohort
report (timely bytes, assignments, gate decision and p-value, actor/critic reports). Writes resume_check.json with exact=True
only if everything is identical, and counts accepted actor updates in the straight run and in the resumed segment (the
cohorts recollected after the restored checkpoint); acceptance requires at least one accepted update after the restore."""
import argparse, hashlib, json, os, shlex, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=HERE.parent); ap.add_argument('--config', required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--cohorts', type=int, required=True)
    ap.add_argument('--interrupt-after', type=int, required=True); ap.add_argument('--device', default='cpu')
    a = ap.parse_args(); root = a.source.resolve(); train = root / 'scripts' / 'x_replicate_train.py'
    def run(d, n):
        # X_TRAIN_LAUNCHER (optional): extra launcher tokens placed before the training script (e.g. a profiler).
        cmd = [sys.executable, *shlex.split(os.environ.get('X_TRAIN_LAUNCHER', '')), str(train), '--source', str(root), '--config', a.config, '--run-dir', str(d),
               '--cohorts', str(n), '--device', a.device]
        subprocess.run(cmd, check=True)
    A, B = a.out / 'straight', a.out / 'interrupted'
    if not (A / 'results.json').exists() or json.loads((A / 'results.json').read_text())['next_cohort'] < a.cohorts:
        run(A, a.cohorts)
    if not (B / 'results.json').exists() or json.loads((B / 'results.json').read_text())['next_cohort'] < a.cohorts:
        if not (B / 'results.json').exists():
            run(B, a.interrupt_after)
        run(B, a.cohorts)
    for p in (root / 'src',):
        sys.path.insert(0, str(p))
    import torch
    from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
    from oran_scheduler.utils.repro_trace import digest
    ca = unpack(torch.load(A / 'checkpoint.pt', map_location='cpu', weights_only=True))
    cb = unpack(torch.load(B / 'checkpoint.pt', map_location='cpu', weights_only=True))
    fields = {k: (digest(ca[k]), digest(cb[k])) for k in ('learner', 'rng', 'next_cohort', 'config', 'duals')}
    ra = json.loads((A / 'results.json').read_text())['reports']; rb = json.loads((B / 'results.json').read_text())['reports']
    strip = lambda r: {k: v for k, v in r.items() if k not in ('seconds', 'checkpointed')}
    reports_equal = [strip(x) == strip(y) for x, y in zip(ra, rb)] if len(ra) == len(rb) else [False]
    exact = all(x == y for x, y in fields.values()) and all(reports_equal) and ca['next_cohort'] == a.cohorts
    accepted = lambda r: any(isinstance(x, dict) and x.get('accepted') for x in ((r.get('update') or {}).get('actor') or []))
    cfgj = json.loads((root / 'configs' / a.config).read_text())
    xc = cfgj.get('x_credit') or {}
    block = (1 if xc.get('baseline') == 'window' else
             int((xc or cfgj.get('x_update_gate') or {}).get('block_cohorts', 1)))   # cohorts per checkpoint block
    resume_point = (a.interrupt_after // block) * block      # first cohort recollected after the restored checkpoint
    out = dict(schema='x-gate-resume-check-v2', exact=exact, cohorts=a.cohorts, interrupt_after=a.interrupt_after,
               config=a.config, device=a.device, field_digests=fields, reports_equal=reports_equal,
               accepted_actor_updates=sum(map(accepted, ra)), resume_point=resume_point,
               accepted_after_resume_point=sum(accepted(r) for r in rb if r['cohort'] >= resume_point),
               straight_checkpoint_sha256=hashlib.sha256((A / 'checkpoint.pt').read_bytes()).hexdigest(),
               gate_decisions=[(r['cohort'], (r['update'].get('x_gate') or {}).get('decision'),
                                (r['update'].get('x_gate') or {}).get('p_value')) for r in ra])
    (a.out / 'resume_check.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != 'field_digests'}, indent=1, default=str))
    return 0 if exact else 5


if __name__ == '__main__':
    sys.exit(main())
