"""Bounded 40-UE, 273-PRB physical acceptance; no optimizer or unbounded CLI knobs."""
import argparse
from pathlib import Path
import torch
from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if not torch.cuda.is_available():raise RuntimeError('Allocated CUDA required')
    from dataclasses import asdict
    p=TemporalProtocol(active_cells=2,users=40,prbs=273,injection=2,deadline=3,ack_delay=1,
                       report_age=1,report_period=1)
    with torch.no_grad():
        row,_=collect_temporal('PF',None,p,layout_seed=45781,cohort_seed=45791,prices=torch.zeros(21,43),
                              greedy=True,record=False)
    if row['scheduled_user_rbg_assignments']<=0:raise RuntimeError('No physical grants')
    atomic_json(args.out,dict(protocol=asdict(p),metrics=row,source=source_fingerprint(Path.cwd()),
        max_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':main()
