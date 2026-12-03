#!/usr/bin/env python3
"""Real-Sionna short-horizon combined 21-cell dimension and memory audit.

No optimizer, no rollout training, no alternate synthetic decoder; bounded to
3 TTIs. The largest step requires explicit --acknowledge-heavy because it may
exceed a short GPU allocation. Always launch within an allocated GPU shell.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time

from oran_scheduler.rl.portfolio.physical_scale_probe import stage_contract, stage_protocol, STAGES
from oran_scheduler.rl.portfolio.campaign_contract import atomic_json,source_fingerprint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=tuple(STAGES), required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--acknowledge-heavy',action='store_true')
    args=parser.parse_args()
    contract=stage_contract(args.stage)
    contract['source_sha256']=source_fingerprint(Path(__file__).resolve().parents[1])
    if args.preflight:
        print(json.dumps(contract,sort_keys=True,indent=2))
        return
    if args.stage=='21cell-fullband' and not args.acknowledge_heavy:
        parser.error('Full 21x40x273 short probe requires --acknowledge-heavy and an external walltime cap')
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Actual allocated CUDA GPU required for physical-scale qualification')
    from oran_scheduler.utils.physical_rng import bootstrap
    from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
    from oran_scheduler.utils.event_rng import event_seed

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.cuda.reset_peak_memory_stats('cuda:0')
    bootstrap(440971, 'PF')
    p=stage_protocol(args.stage)
    linked_cells=set()
    observed_ues=set()
    class Observer:
        def decoded(self,cell,tx,outcome,links,retries):
            if links:
                linked_cells.add(int(cell))
                for u in links: observed_ues.add((int(cell),int(u)))
        def transition(self,*args):
            pass

    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.no_grad():
        row,_=collect_temporal('PF',None,p,layout_seed=440971,cohort_seed=440997,
            prices=torch.zeros(21,43,dtype=torch.float64),device='cuda:0',
            greedy=True,record=False,trace=Observer())
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    if row['physical_ttis']!=p.total or row['offered_bytes']!=contract['offered_packet_bytes']:
        raise AssertionError('Full original-demand / physical-clock mismatch')
    if row['timely_bytes']+row['failed_bytes']!=row['offered_bytes']:
        raise AssertionError('Original demand did not close')
    if linked_cells!=set(range(21)):
        raise AssertionError(f'Not all 21 active cells transmitted: {sorted(linked_cells)}')
    if row['scheduled_user_rbg_assignments']<=0:
        raise AssertionError('PF baseline produced no physical grants')
    atomic_json(args.out,dict(**contract,protocol=asdict(p),metrics=row,
        seconds=elapsed,linked_cells=sorted(linked_cells),
        unique_ue_links=len(observed_ues),
        cuda_device=torch.cuda.get_device_name(0),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0'),
        max_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        full_campaign_authorized=False))
    print('COMBINED_PHYSICAL_SCALE_PROBE_PASS',str(args.out),flush=True)

if __name__=='__main__':
    main()
