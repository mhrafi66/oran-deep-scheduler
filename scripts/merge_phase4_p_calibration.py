"""Combine separately executed whole held-out episodes of the same physical experiment."""
import argparse
import json
from pathlib import Path
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint
from oran_scheduler.rl.portfolio.p_calibration import evaluate_episodes


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('shards',type=Path,nargs='+')
    a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    shards=[json.loads(p.read_text()) for p in a.shards]
    keys=('source_sha256','config','runtime','device')
    identity={k:shards[0][k] for k in keys}
    if identity['source_sha256']!=source_fingerprint(Path(__file__).resolve().parents[1]):
        raise ValueError('Calibration checkout changed')
    if any(any(s[k]!=identity[k] for k in keys) for s in shards):raise ValueError('Different forecast experiments')
    result=evaluate_episodes(sorted([r for s in shards for r in s['episodes']],key=lambda r:r['episode']))
    atomic_json(a.out,dict(**identity,**result))
    if not result['passed']:raise SystemExit(2)


if __name__=='__main__':main()
