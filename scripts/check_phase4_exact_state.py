#!/usr/bin/env python3
"""Exact comparison of all checkpointed states, replay, optimizer and RNG."""
import argparse
import json
import torch
from check_phase4_w_v11_resume_equivalence import checkpoint_mismatches
from oran_scheduler.utils.repro_trace import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--continuous',required=True);p.add_argument('--resumed',required=True)
    p.add_argument('--expected-cohorts',type=int)
    args=p.parse_args()
    a=torch.load(args.continuous,map_location='cpu',weights_only=True)
    b=torch.load(args.resumed,map_location='cpu',weights_only=True)
    if a.get('schema')!='phase4-cohort-checkpoint-v3' or b.get('schema')!=a.get('schema'):
        raise ValueError('Both checkpoints must come from the integrated trainer')
    if args.expected_cohorts is not None and any(x.get('next_cohort')!=args.expected_cohorts for x in (a,b)):
        raise ValueError('One or both branches failed to advance to the requested boundary')
    if any('sionna' not in x['rng'] or not x['rng']['sionna'] for x in (a,b)):
        raise ValueError('Missing physical RNG state')
    errors=checkpoint_mismatches(a,b)
    if not errors and digest(a)!=digest(b):
        errors.append('Bitwise content/type mismatch in otherwise equal checkpoint')
    print(json.dumps(dict(passed=not errors,mismatches=errors,cohorts=a['next_cohort'])))
    if errors:raise SystemExit(2)


if __name__=='__main__':main()
