#!/usr/bin/env python3
"""Deterministic X device smoke and same-weights CPU/CUDA comparison (no training).

1. Serialize the canonical CPU initial actor and critic (bootstrap(config seed) on CPU) to --out/cpu_initial.pt, the
   exact tensors of every CPU run of this checkout.
2. Load those tensors on --device; run the 16-TTI greedy rollout of the config's first pilot seed twice; both runs must
   give identical per-(TTI, cell) allocations and ledgers (determinism).
3. On the public inputs recorded by the device run, rebuild the greedy construction on the device AND on CPU from the
   same tensors (observations copied to CPU): report decisions whose greedy choice differs, the largest absolute logit
   difference, and the smallest |STOP margin|. Identical serialized weights + identical inputs must give identical greedy
   decisions wherever the margin exceeds the numerical difference; a difference elsewhere is reported, not hidden.
Exit 0 on determinism; 4 if the device run is not reproducible."""
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', type=Path, default=HERE.parent); ap.add_argument('--config', default='temporal/X.json')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--seed', type=int, default=22490017)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); root = a.source.resolve()
    for p in (HERE, root / 'scripts', root / 'src', root):
        sys.path.insert(0, str(p))
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4'))); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    from oran_scheduler.rl.portfolio.campaign_contract import validate_config, source_fingerprint
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.checkpoint_v2 import runtime_contract
    from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.utils.physical_rng import bootstrap
    from oran_scheduler.utils.repro_trace import digest
    from run_phase4_portfolio_world_smoke import ACTORS
    from x_panel import recording, classify
    cfg = validate_config(json.loads((root / 'configs' / a.config).read_text()))
    a.out.mkdir(parents=True, exist_ok=True)
    bootstrap(cfg['seed'], 'X'); cpu = IndependentLearner('X', ACTORS['X'](), cfg)
    weights = dict(actor=cpu.actor.state_dict(), critic=cpu.critic.state_dict())
    torch.save(weights, a.out / 'cpu_initial.pt')
    dev_actor = ACTORS['X']().to(a.device); dev_actor.load_state_dict({k: v.to(a.device) for k, v in weights['actor'].items()})
    dev_actor.eval(); cpu.actor.eval()
    protocol = TemporalProtocol(**cfg['temporal']); prices = torch.full((21, 43), .1, dtype=torch.float64)

    def rollout():
        torch.manual_seed(a.seed + 777)
        row, traj = collect_temporal('X', dev_actor, protocol, layout_seed=a.seed, cohort_seed=a.seed, prices=prices,
                                     device=a.device, greedy=True)
        alloc = {f'{r.tti_index}-{c}': digest(s.native_trace.allocation.candidate_by_user_slot.cpu()) for r in traj.records
                 for c, s in sorted(r.actors.items())}
        return row, traj, alloc
    with torch.no_grad():
        row1, traj, alloc1 = rollout(); row2, _, alloc2 = rollout()
    deterministic = row1 == row2 and alloc1 == alloc2
    diffs = []; max_logit = 0.; min_margin = float('inf'); n = 0
    with torch.no_grad():
        for r in traj.records:
            for c, s in sorted(r.actors.items()):
                obs, aux = s.observation, s.x_aux
                with recording() as rd:
                    td = dev_actor(obs, aux, greedy=True)
                cobs = _to(obs, 'cpu'); caux = _to(aux, 'cpu')
                with recording() as rc:
                    tc = cpu.actor(cobs, caux, greedy=True)
                for (ld, _, ad), (lc, _, ac) in zip(rd.calls, rc.calls):
                    if ld.shape == lc.shape:
                        max_logit = max(max_logit, float((ld.cpu() - lc).abs().max()))
                for x in classify(rc.calls):
                    min_margin = min(min_margin, abs(x['margin'])); n += 1
                same = torch.equal(td.allocation.candidate_by_user_slot.cpu(), tc.allocation.candidate_by_user_slot)
                if not same:
                    diffs.append(dict(tti=r.tti_index, cell=c))
    report = dict(schema='x-gpu-smoke-v1', source_sha256=source_fingerprint(root), device=a.device, runtime=runtime_contract(),
                  seed=a.seed, cpu_initial_actor_sha256=digest(weights['actor']), deterministic_repeat=deterministic,
                  device_greedy_row=row1, cpu_vs_device_states_with_different_allocation=diffs,
                  states=len(alloc1), genuine_decisions=n, max_abs_logit_difference=max_logit,
                  min_abs_stop_margin_cpu=min_margin)
    (a.out / 'gpu_smoke.json').write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != 'runtime'}, indent=1, default=str))
    return 0 if deterministic else 4


def _to(obj, device):
    from oran_scheduler.rl.portfolio.physical_trajectory import _tree_copy
    return _tree_copy(obj, device)


if __name__ == '__main__':
    sys.exit(main())
