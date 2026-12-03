#!/usr/bin/env python3
"""Exact comparison of all checkpointed states, replay, optimizer and RNG."""
import argparse
import json
import torch
from check_phase4_w_v11_resume_equivalence import checkpoint_mismatches


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--continuous',required=True);p.add_argument('--resumed',required=True)
    args=p.parse_args()
    a=torch.load(args.continuous,map_location='cpu',weights_only=True)
    b=torch.load(args.resumed,map_location='cpu',weights_only=True)
    if a.get('schema')!='phase4-cohort-checkpoint-v2' or b.get('schema')!=a.get('schema'):
        raise ValueError('Both checkpoints must come from the integrated trainer')
    errors=checkpoint_mismatches(a,b)
    print(json.dumps(dict(passed=not errors,mismatches=errors,cohorts=a['next_cohort'])))
    if errors:raise SystemExit(2)


if __name__=='__main__':main()
