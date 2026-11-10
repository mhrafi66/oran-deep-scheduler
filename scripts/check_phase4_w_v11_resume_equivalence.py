#!/usr/bin/env python3
"""Strict checkpoint-equivalence check for v1.0 uninterrupted vs resumed W.

Run the SAME fixed-seed v1.0 training once continuously and once as a split
run (e.g., 1 episode then 4 total with --resume), then compare resulting
checkpoints with this CPU-only tool. No training is performed by this tool.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch


def checkpoint_mismatches(x, y, *, path='root', max_results=30):
    """Compare exactly, including optimizer moments, service duals, RNG and reports.

    No fuzzy tolerance: this is a strict reproducibility gate. NaNs are
    treated as mismatch, except scalar NaN is not expected in valid evidence.
    """
    errors=[]
    def rec(a,b,p):
        if len(errors)>=max_results:
            return
        if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
            if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):
                errors.append(f'{p}: tensor/type mismatch')
            elif not torch.equal(a.cpu(),b.cpu()):
                errors.append(f'{p}: tensor differs {tuple(a.shape)} vs {tuple(b.shape)}')
            return
        if type(a) is not type(b):
            errors.append(f'{p}: type mismatch {type(a).__name__} vs {type(b).__name__}')
        elif isinstance(a,dict):
            if set(a)!=set(b):
                errors.append(f'{p}: dictionary keys differ')
            else:
                for key in sorted(a,key=str):
                    rec(a[key],b[key],f'{p}.{key}')
        elif isinstance(a,(tuple,list)):
            if len(a)!=len(b):
                errors.append(f'{p}: sequence length differs')
            else:
                for i,(left,right) in enumerate(zip(a,b)):
                    rec(left,right,f'{p}[{i}]')
        elif a!=b:
            errors.append(f'{p}: values differ')
    rec(x,y,path)
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuous',type=Path,required=True)
    parser.add_argument('--resumed',type=Path,required=True)
    args=parser.parse_args()
    x=torch.load(args.continuous.expanduser(),map_location='cpu',weights_only=True)
    y=torch.load(args.resumed.expanduser(),map_location='cpu',weights_only=True)
    if x.get('schema') != 'W-v10-constrained-bounded-cohorts' or y.get('schema')!=x.get('schema'):
        raise ValueError('Both inputs must be genuine v1.0 W checkpoint dictionaries')
    # Different output filenames/paths are irrelevant; Git HEAD is recorded
    # for provenance and should be identical when both runs used one source.
    issues=checkpoint_mismatches(x,y)
    result=dict(schema='W-v11-strict-resume-equivalence',passed=not issues,
                continuous_episode=x.get('next_episode'),resumed_episode=y.get('next_episode'),
                mismatch_count=len(issues),mismatches=issues)
    print('W_V11_RESUME_EQUIVALENCE',json.dumps(result,sort_keys=True))
    if issues:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
