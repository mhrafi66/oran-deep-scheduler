#!/usr/bin/env python3
"""Match baseline/improved seed rows and denominators; no learning verdict from loss."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline',type=Path,required=True);p.add_argument('--improved',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();b=json.loads(a.baseline.read_text());i=json.loads(a.improved.read_text())
if b['architecture']!=i['architecture'] or b['source_sha256']!=i['source_sha256']:raise ValueError('Different architecture/source')
for key in ('temporal','seed','cohorts','epochs','gae_lambda','evaluation_seeds'):
    if b['config'][key]!=i['config'][key]:raise ValueError(f'Unmatched {key}')
br={(r['seed'],r['label']):r for r in b['rows']};ir={(r['seed'],r['label']):r for r in i['rows']}
if set(br)!=set(ir):raise ValueError('Unmatched seed/policy rows')
rows=[]
for key in sorted(br):
    left,right=br[key],ir[key]
    if left['offered_bytes']!=right['offered_bytes']:raise ValueError('Policy-dependent demand denominator')
    rows.append(dict(seed=key[0],label=key[1],offered_bytes=left['offered_bytes'],
        baseline_timely_bytes=left['timely_bytes'],improved_timely_bytes=right['timely_bytes'],
        difference_bytes=right['timely_bytes']-left['timely_bytes']))
if a.output.exists():raise FileExistsError(a.output)
a.output.write_text(json.dumps(dict(rows=rows,interpretation='Matched pilot effects; D1/D2 causality and generalization unestablished'),indent=2)+'\n')
print(a.output)
