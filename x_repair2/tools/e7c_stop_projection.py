"""E7c: project each per-cohort policy-gradient step (-g) onto the gradient of the greedy STOP margins (initial actor).
Positive = the update direction raises STOP logits relative to the best legal alternative (toward greedy STOP)."""
import sys, json
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1], memo=False)
import torch, xenv
from pathlib import Path
import xcredit as XC
E6 = Path(sys.argv[2]); E7 = Path(sys.argv[3])
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg)
init = torch.load(E6 / 'initial_learner.pt', weights_only=False); learner.actor.load_state_dict(init['actor'])
actor = learner.actor; params = list(actor.parameters())
# differentiable version: capture logits with graph
import oran_scheduler.rl.portfolio.x_actor as XA, oran_scheduler.rl.portfolio.x_bundles as XB
cap = {'band': [], 'goal': []}
orig_a, orig_b = XA.masked_choice, XB.masked_choice
def ca(logits, legal, action=None, **kw):
    if logits.dim() == 2 and logits.shape[0] == 18: cap['band'].append((logits, legal))
    return orig_a(logits, legal, action, **kw)
def cb(logits, legal, action=None, **kw):
    if logits.dim() == 1 and logits.shape[0] == 41: cap['goal'].append((logits, legal))
    return orig_b(logits, legal, action, **kw)
XA.masked_choice, XB.masked_choice = ca, cb
terms_b, terms_g = [], []
for f in sorted(E6.glob('cohort_*.pt'))[:6]:
    d = torch.load(f, weights_only=False); xh.upgrade_legacy(d['traj'])
    for rec in d['traj'].records:
        for c, snap in rec.actors.items():
            cap['band'].clear(); cap['goal'].clear()
            snap.replay(actor)
            lg, legal = cap['band'][0]
            gen = legal[:, 1:].any(-1)
            if bool(gen.any()):
                best = lg[:, 1:].masked_fill(~legal[:, 1:], -1e9).max(-1).values
                terms_b.append((lg[:, 0] - best)[gen])
            if cap['goal']:
                gl, gm = cap['goal'][0]
                if bool(gm[1:].any()):
                    terms_g.append(gl[0] - gl[1:][gm[1:]].max())
    del d
mb = torch.cat(terms_b).mean(); mg = torch.stack(terms_g).mean()
gb = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(torch.autograd.grad(mb, params, retain_graph=True, allow_unused=True), params)])
gg = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(torch.autograd.grad(mg, params, allow_unused=True), params)])
gb, gg = gb.double(), gg.double()
out = dict(initial_band_margin=float(mb), initial_goal_margin=float(mg), estimators={})
for name in sys.argv[4].split(','):
    G = torch.load(E7 / name, weights_only=False)['grads']
    for est, kinds in G.items():
        rows = []
        for g in kinds['all']:
            step = -g / g.norm()
            rows.append((float(step @ gb / gb.norm()), float(step @ gg / gg.norm()), float(step @ gb)))
        cb_ = [r[0] for r in rows]; cg_ = [r[1] for r in rows]
        out['estimators'][est] = dict(band_cos_mean=sum(cb_) / len(cb_), band_toward_stop=sum(x > 0 for x in cb_),
                                      goal_cos_mean=sum(cg_) / len(cg_), goal_toward_stop=sum(x > 0 for x in cg_), cohorts=len(rows),
                                      band_cos=cb_)
        print(f"{est:22s} band cos {out['estimators'][est]['band_cos_mean']:+.3f} toward STOP {out['estimators'][est]['band_toward_stop']}/{len(rows)} | goal cos {out['estimators'][est]['goal_cos_mean']:+.3f} toward STOP {out['estimators'][est]['goal_toward_stop']}/{len(rows)}", flush=True)
(E7 / ('stop_projection_' + sys.argv[4].replace(',', '_') + '.json')).write_text(json.dumps(out, indent=1))
print('initial margins band', float(mb), 'goal', float(mg))
