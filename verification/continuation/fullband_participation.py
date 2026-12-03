"""Summarize each cell and service class using physical receiver identities from a completed probe."""
import argparse
import json
from pathlib import Path
from statistics import median
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('probe',type=Path)
    a=ap.parse_args()
    r=json.loads(a.probe.read_text())
    p=r['protocol']
    if (r['source']!=source_fingerprint('.') or (p['active_cells'],p['users'],p['prbs'])!=(21,40,273)
            or not r['closed'] or len(r['physics'])!=r['clock']):
        raise ValueError('Expected a completed source-matched fullband ledger')
    ids=set(r['links'])
    cells=[]
    for c in range(21):
        users=[u for u in range(40) if c*40+u in ids]
        by_class=[sum(u%3==k for u in users) for k in range(3)]
        cells.append(dict(cell=c,decoded_ids=users,decoded_by_class=by_class))
    counts=[len(x['decoded_ids']) for x in cells]
    print(json.dumps(dict(source=r['source'],decoded=len(ids),admitted=840,
        fraction=len(ids)/840,per_cell_minimum=min(counts),per_cell_median=median(counts),
        per_cell_maximum=max(counts),cell_class_strata_with_decodes=sum(bool(n) for c in cells for n in c['decoded_by_class']),
        cells=cells),indent=2))


if __name__=='__main__':main()
