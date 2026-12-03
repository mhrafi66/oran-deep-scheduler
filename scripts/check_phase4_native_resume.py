"""Compare complete serialized learner, replay/label history, physical world, clocks and all RNGs."""
import argparse
from pathlib import Path
import torch
from oran_scheduler.utils.repro_trace import digest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('uninterrupted',type=Path)
    ap.add_argument('resumed',type=Path)
    a=ap.parse_args()
    load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
    x,y=load(a.uninterrupted),load(a.resumed)
    if set(x)!=set(y):raise ValueError('Native checkpoint schema differs')
    for k in x:
        if digest(x[k])!=digest(y[k]):raise ValueError(f'Exact native continuation differs at {k}')
    print('NATIVE_RESUME_EXACT',digest(x))


if __name__=='__main__':main()
