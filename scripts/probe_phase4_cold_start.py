"""Two independent bounded actor/PHY starts, optionally against the exact frozen tree."""
import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
HISTORICAL = 'fdc18a76a04989e458b734d212a847988ca892d84b56e1c50af3d5084b9f55a3'


def tracing():
    # Read the observer from the corrected checkout even when targeting old code.
    import importlib.util
    spec = importlib.util.spec_from_file_location('phase4_trace_probe', HERE/'src/oran_scheduler/utils/repro_trace.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(args):
    tree = args.tree.resolve()
    sys.path[:0] = [str(tree/'src'), str(tree/'scripts')]
    import random
    import numpy as np
    import torch
    from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint, validate_config
    from run_phase4_portfolio_world_smoke import ACTORS
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
    from oran_scheduler.rl.portfolio.checkpoint_v2 import rng_state, runtime_contract
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol

    fingerprint = source_fingerprint(tree)
    historical = fingerprint == HISTORICAL
    if tree != HERE and not historical:
        raise ValueError('Alternate tree must be the supplied, fingerprinted merged baseline')
    cfg = validate_config(json.loads((tree/'configs/temporal'/f'{args.arch}.json').read_text()))
    p = TemporalProtocol(**cfg['temporal'])
    seed = cfg['seed']
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if args.device == 'cuda:0' and not torch.cuda.is_available():
        raise RuntimeError('Selected CUDA probe requires an allocated GPU')
    if historical:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed + ord(args.arch))
    else:
        from oran_scheduler.utils.physical_rng import bootstrap
        bootstrap(seed, args.arch)

    record = tracing().Recorder(args.trace.open('x'))
    def streams(label):
        state = rng_state()
        for key in ('torch_cpu', 'torch_cuda', 'python', 'numpy'):
            record.emit(label+'/'+key, state[key])
        phy = getattr(sys.modules.get('sionna.phy'), 'config', None)
        if phy is not None:
            # Reading the lazy Python and NumPy properties can create objects.
            # Historical processes never consume these here. Inspect only
            # materialized handles to avoid changing the uninstrumented path.
            record.emit(label+'/sionna.seed', phy.seed)
            for d in phy.available_devices:
                record.emit(label+'/sionna.torch/'+d, phy.torch_rng(d).get_state())
            for name in ('py_rng', 'np_rng'):
                if getattr(phy, '_'+name) is not None:
                    gen = getattr(phy, name)
                    record.emit(label+'/sionna.'+name, gen.getstate() if name=='py_rng' else gen.bit_generator.state)

    binding = dict(source_sha256=fingerprint, config=cfg, device=args.device, ttis=args.ttis,
                   runtime=runtime_contract())
    args.trace.with_suffix('.binding.json').write_text(json.dumps(binding,sort_keys=True,indent=2)+'\n')
    record.emit('binding', binding)
    streams('initial-seed')
    actor = ACTORS[args.arch]().to(args.device)
    record.emit('actor.constructor', actor.state_dict())
    learner = IndependentLearner(args.arch, actor, cfg)
    for k, v in learner.state_dict().items():
        record.emit('initialized/'+k, v)
    streams('model-ready')
    from oran_scheduler.rl.portfolio import temporal_collection as tc
    streams('temporal-import')
    duals = WServiceDualController()
    if args.arch == 'S':
        from oran_scheduler.rl.portfolio.s_teacher import warm_start
        record.emit('S/demonstrations', warm_start(learner, duals.snapshot()))
        record.emit('S/post-demonstration-learner', learner.state_dict())
    learner.prepare_collection()
    clock = {'tti': 0}
    seen = set()
    base_cir = tc.TemporalRadio._cir
    def cir(radio, u, t, **kw):
        result = base_cir(radio, u, t, **kw)
        if (u,t) not in seen:
            seen.add((u,t))
            record.emit(f'cir/{t}/{u}', result)
        return result
    tc.TemporalRadio._cir = cir
    base_act = tc.act_portfolio_world
    def act(**kw):
        cid = kw['serving_cell_index']
        key = f'tti/{clock["tti"]}/cell/{cid}'
        gen = kw.get('generator')
        record.emit(key+'/sampling-before', (gen.get_state() if gen is not None else
            torch.get_rng_state() if args.device=='cpu' else torch.cuda.get_rng_state(args.device)))
        out = base_act(**kw)
        record.emit(key+'/native-action', out.physical_action.native)
        record.emit(key+'/frozen-plan', out.physical_action.physical.transmission)
        return out
    tc.act_portfolio_world = act
    with torch.no_grad():
        world = tc.TemporalWorld(p, layout_seed=seed, cohort_seed=seed, prices=duals.snapshot(), version=0, device=args.device)
        top = world.radio.top
        for f in fields(top):
            if f.name != 'grid':
                record.emit('topology/'+f.name, getattr(top, f.name))
        streams('world-ready')
        def decoded(cid, tx, outcome, links, retries):
            record.emit(f'tti/{clock["tti"]}/decoded/{cid}', (outcome, links, retries))
        world.net.post_decode_observer = decoded
        for t in range(args.ttis):
            clock['tti'] = t
            r = world.radio
            record.emit(f'tti/{t}/published', (r.report_key, r.report, r.rates, r.valid))
            for c in range(p.active_cells):
                state = world.net.states[c]
                record.emit(f'tti/{t}/public/{c}', (state.packets,state.tensors))
            tr, _, _ = world.policy_step(args.arch, actor, greedy=False, record=True)
            for c in range(p.active_cells):
                step = tr.cells[c]
                record.emit(f'tti/{t}/service/{c}', (step.scheduled,step.reward_and_costs,
                    step.next_state.packets.arrived_feedback if step.next_state is not None else ()))
            streams(f'tti/{t}/after')
    record.emit('completed', args.ttis)
    record.stream.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tree', type=Path, default=HERE)
    ap.add_argument('--arch', choices=list('RSTWXP'), required=True)
    ap.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    ap.add_argument('--ttis', type=int, choices=range(1,5), default=3)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--trace', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.trace:
        worker(args)
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONHASHSEED='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS','4'), PYTHONDONTWRITEBYTECODE='1')
    statuses = []
    for name in ('a','b'):
        cmd = [sys.executable, str(Path(__file__).resolve()), '--arch', args.arch, '--tree', str(args.tree.resolve()),
               '--device', args.device, '--ttis', str(args.ttis), '--out', str(out), '--trace', str(out/f'{name}.jsonl')]
        with (out/f'{name}.log').open('x') as log:
            statuses.append(subprocess.run(cmd, cwd=args.tree, env=env, stdout=log, stderr=subprocess.STDOUT).returncode)
    result = dict(passed=False, architecture=args.arch, device=args.device, worker_exit=statuses)
    if statuses == [0,0]:
        result.update(tracing().compare(out/'a.jsonl',out/'b.jsonl'))
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result), flush=True)
    if not result['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
