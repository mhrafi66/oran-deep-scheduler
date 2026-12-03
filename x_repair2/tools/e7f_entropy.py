"""E7f: does the entropy bonus drive the in-training block agreement? cell_immediate block LOO (E6 cohorts 0-5 / 6-11),
native surrogate_gradient with entropy coefficient 0.001 vs 0."""
import sys, json
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1], memo=False)
import torch, xenv
from pathlib import Path
from oran_scheduler.rl.portfolio.x_credit import block_batches
from oran_scheduler.rl.portfolio.x_evidence_gate import surrogate_gradient, sign_flip_agreement
E6 = Path(sys.argv[2])
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg)
init = torch.load(E6 / 'initial_learner.pt', weights_only=False); learner.actor.load_state_dict(init['actor'])
out = {}
for name, ks in (('block_a', range(0, 6)), ('block_b', range(6, 12))):
    trajs = []
    for k in ks:
        d = torch.load(E6 / f'cohort_{k:02d}.pt', weights_only=False); trajs.append(xh.upgrade_legacy(d['traj'])); prices = d['prices']; del d
    # legacy E6 trajectories lack per-UE feedback: rebuild it from the saved per-UE ledger extras
    for k, t in zip(ks, trajs):
        ex = torch.load(E6 / f'cohort_{k:02d}.pt', weights_only=False)['extras']
        for rec in t.records:
            ue = torch.zeros(21, 2, 40, dtype=torch.float64)
            ue[:2, 0] = ex['timely'][rec.tti_index].double()
            object.__setattr__(rec, 'ue_feedback', ue)
    # failed per UE is not in the E6 extras; with uniform 0.1 class duals the failed term enters D only via class sums,
    # so per-class failures are spread to the class's first UE (exact for D, which sums over each class)
        for rec in t.records:
            f = ex['failed'][rec.tti_index].double()
            for kk in range(3):
                rec.ue_feedback[:2, 1, kk] = f[:, kk]
    batches = block_batches(trajs, prices, lag=1, active_cells=2)
    for ent in (0.001, 0.0):
        gs = [surrogate_gradient(learner.actor, b, entropy_coefficient=ent) for b in batches]
        r = sign_flip_agreement(gs); out[f'{name}_ent{ent}'] = dict(p=r['p_value'], mean_cos=r['mean_pairwise_cosine'])
        print(name, ent, r['p_value'], round(r['mean_pairwise_cosine'], 3), flush=True)
json.dump(out, open('/home/claude/x2/runs/e7/e7f_entropy.json', 'w'), indent=1)
