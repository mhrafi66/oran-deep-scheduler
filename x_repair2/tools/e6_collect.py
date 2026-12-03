"""E6: K on-policy cohorts from the canonical initial X actor (native training seeds), saved with per-UE ledgers."""
import sys, time, json
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1]); out = sys.argv[2]; ks = [int(x) for x in sys.argv[3].split(',')]
import torch, xenv
from pathlib import Path
Path(out).mkdir(parents=True, exist_ok=True)
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg); actor = learner.actor.eval()
from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
from oran_scheduler.utils.repro_trace import digest
duals = WServiceDualController(); p = xenv.protocol(cfg); seed = cfg['seed']
torch.save(dict(actor=actor.state_dict(), critic=learner.critic.state_dict()), f'{out}/initial_learner.pt')
for k in ks:
    f = Path(out) / f'cohort_{k:02d}.pt'
    if f.exists():
        continue
    t0 = time.time()
    row, traj, frames, extras, _ = xh.collect_rich(actor, p, layout_seed=seed, cohort_seed=seed + 1009 * k, prices=duals.snapshot())
    torch.save(dict(k=k, cohort_seed=seed + 1009 * k, row=row, traj=traj, frames=frames, extras=extras,
                    prices=duals.snapshot(), actor_sha=digest(actor.state_dict())), f.with_suffix('.tmp'))
    f.with_suffix('.tmp').rename(f)
    print('E6', k, round(time.time() - t0, 1), json.dumps(row), f'{f.stat().st_size/1e6:.1f}MB', flush=True)
