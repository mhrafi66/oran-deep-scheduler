#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from oran_scheduler.rl.portfolio.acceptance_checks import validate_learning_evidence
p=argparse.ArgumentParser(description='Reject no-op, rejected-only and incomplete selector training')
p.add_argument('results',type=Path)
a=p.parse_args()
print(json.dumps(validate_learning_evidence(json.loads(a.results.read_text())),indent=2))
