#!/usr/bin/env python3
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
for name in ('latest.json','results.json'):
    path=a.directory/name
    if path.exists():print(name, json.dumps(json.loads(path.read_text()),indent=2))
for path in sorted(a.directory.glob('cohort_*.json')):
    r=json.loads(path.read_text());print(r['cohort'],r['phase']['name'],r['metrics']['timely_bytes'],r['metrics']['offered_bytes'])
