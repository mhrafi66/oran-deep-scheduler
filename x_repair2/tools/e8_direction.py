"""E8: does a pooled PPO update built from each credit estimator improve physical delivery? (CRN-matched evaluation)

Update: the 12 E6 cohorts of the initial actor form one pooled block. native = exact native component PPO
(pooled_prefix_ppo_epochs, native advantages); other estimators = per-decision PPO (goal, bundle and per-band residual
ratios) with the native trust guards evaluated on the 16 component log ratios. 2 epochs, clip 0.1, Adam 1e-4, clip 1.
Evaluation: held-out cohorts of the training layout (indices 12..), sampled (same policy seeds) and greedy, plus the
four predeclared pilot seeds greedy; initial and updated actors see identical worlds (common random numbers).
"""
import sys, json, time, copy, math
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1])
import torch, xenv
from pathlib import Path
import xcredit as XC, xest
from oran_scheduler.rl.portfolio.prefix_training import freeze_prefix_batch, replay_components
from oran_scheduler.rl.portfolio.x_evidence_gate import pooled_prefix_ppo_epochs
from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
from oran_scheduler.utils.repro_trace import digest

E6 = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
ESTS = sys.argv[4].split(','); HELD = [int(x) for x in sys.argv[5].split(',')]; PILOT = [int(x) for x in sys.argv[6].split(',') if x]
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg)
init = torch.load(E6 / 'initial_learner.pt', weights_only=False)
learner.actor.load_state_dict(init['actor']); learner.critic.load_state_dict(init['critic'])
actor0 = learner.actor.eval(); critic = learner.critic.eval()
T = 16


class Lite:
    def __init__(self, traj, adv, scale):
        self.trajectory, self.frames, self.advantages, self.advantage_scale = traj, (None,) * len(traj.records), adv, scale


cohorts, natives = [], []
for f in sorted(E6.glob('cohort_*.pt')):
    d = torch.load(f, weights_only=False); xh.upgrade_legacy(d['traj'])
    b = freeze_prefix_batch(d['traj'], d['frames'], critic, d['prices'], trace_lambda=cfg['gae_lambda'])
    natives.append(Lite(d['traj'], b.advantages, b.advantage_scale))
    cohorts.append(dict(traj=d['traj'], extras=d['extras'], prices=d['prices'], k=d['k']))
    del d, b
K = len(cohorts)
block = xest.Block(cohorts, lag=1, native=[{k: v / n.advantage_scale for k, v in n.advantages.items()} for n in natives])
reference = copy.deepcopy(actor0).requires_grad_(False)

# decision tables and behavior log-probs (frozen reference)
entries = []
with torch.no_grad():
    for k, d in enumerate(cohorts):
        for rec in d['traj'].records:
            t = rec.tti_index
            for c, snap in sorted(rec.actors.items()):
                live, blp, bent, legal = XC.replay(reference, snap)
                decs = XC.decisions(snap, legal); users = block.band_users(k, t, c)
                idx, old = [], []
                for dec in decs:
                    if dec[0] == 'goal': j = 2 * dec[1]; old.append(float(live.component_logps[j]))
                    elif dec[0] == 'bundle': j = 2 * dec[1] + 1; old.append(float(live.component_logps[j]))
                    else: j = 8 + dec[1]; old.append(float(blp[dec[1], dec[2]]))
                    idx.append(j)
                if not torch.allclose(live.component_logps.double(), snap.old_components.double(), atol=2e-4, rtol=2e-5):
                    raise RuntimeError('reference does not reproduce behavior likelihood')
                if decs:
                    entries.append(dict(k=k, t=t, c=c, snap=snap, decs=decs, idx=idx, old=torch.tensor(old), users=users))
print('E8 entries', len(entries), flush=True)


def decision_ppo(actor, est, epochs=2, clip=.1, ent_coef=.001, max_log_ratio=.2, lr=1e-4):
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    advs = [torch.tensor([block.adv(est, e['k'], e['t'], e['c'], dec, j, e['users']) for dec, j in zip(e['decs'], e['idx'])],
                         dtype=torch.float32) for e in entries]
    allv = torch.cat(advs); scale = float(allv.std()) or 1.
    frames = K * T; reports = []
    for epoch in range(epochs):
        before = copy.deepcopy(actor.state_dict()); ob = copy.deepcopy(opt.state_dict())
        opt.zero_grad(set_to_none=True)
        for e, a in zip(entries, advs):
            live, blp, bent, legal = XC.replay(actor, e['snap'])
            comp_delta = (live.component_logps - e['snap'].old_components.to(live.component_logps))[e['snap'].genuine]
            if bool(comp_delta.numel()) and float(comp_delta.abs().max()) > max_log_ratio:
                return reports + [dict(epoch=epoch, accepted=False, reason='pre-update trust guard')], scale
            new = torch.stack([live.component_logps[j] if j < 8 else blp[dec[1], dec[2]] for dec, j in zip(e['decs'], e['idx'])])
            r = (new - e['old']).exp(); aa = a / scale
            loss = -torch.minimum(r * aa, r.clamp(1 - clip, 1 + clip) * aa).sum()
            loss = (loss - ent_coef * (live.component_entropies * e['snap'].genuine).sum()) / frames
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        opt.step()
        drift = 0.; kl = 0.
        with torch.no_grad():
            for e in entries:
                new, _ = replay_components(actor, e['snap'])
                lr_ = (new - e['snap'].old_components.to(new))[e['snap'].genuine]
                if lr_.numel():
                    kl += float((lr_.exp() - 1 - lr_).sum()) / frames; drift = max(drift, float(lr_.abs().max()))
        ok = drift <= max_log_ratio and kl <= .02 * 21
        if not ok:
            actor.load_state_dict(before); opt.load_state_dict(ob)
        reports.append(dict(epoch=epoch, accepted=ok, gradient_norm=float(norm), max_log_ratio=drift, world_kl=kl))
        if not ok:
            break
    return reports, scale


def margins(actor):
    goal, band = [], []
    with torch.no_grad():
        for e in entries:
            live, blp, bent, legal, goals, logits = XC.replay(actor, e['snap'], margins=True)
            m = XC.greedy_margins(goals, logits, legal)
            if 'goal' in m: goal.append(m['goal'])
            band += m.get('band', [])
    g = torch.tensor(goal); b = torch.tensor(band)
    return dict(goal_mean=float(g.mean()), goal_stop_frac=float((g > 0).double().mean()), band_mean=float(b.mean()),
                band_stop_frac=float((b > 0).double().mean()), n_goal=len(goal), n_band=len(band))


actors = {'initial': actor0}
upd = {}
for est in ESTS:
    a = copy.deepcopy(actor0).train(); t0 = time.time()
    if est == 'native':
        opt = torch.optim.Adam(a.parameters(), lr=1e-4)
        rep = pooled_prefix_ppo_epochs(a, reference, opt, natives, epochs=2, entropy_coefficient=.001); scale = None
    else:
        rep, scale = decision_ppo(a, est)
    a.eval(); actors[est] = a
    dl2 = math.sqrt(sum(float((p - q).double().square().sum()) for p, q in zip(a.parameters(), actor0.parameters())))
    upd[est] = dict(reports=rep, advantage_scale=scale, parameter_change_l2=dl2, seconds=round(time.time() - t0), margins=margins(a),
                    weights_sha256=digest(a.state_dict()))
    torch.save(a.state_dict(), OUT / f'actor_{est}.pt')
    print('E8 update', est, json.dumps({k: v for k, v in upd[est].items() if k != 'reports'}), [r.get('accepted') for r in rep], flush=True)
upd['initial'] = dict(margins=margins(actor0))
(OUT / 'e8_updates.json').write_text(json.dumps(upd, indent=1))

prices = torch.full((21, 43), .1, dtype=torch.float64)
p = xenv.protocol(cfg); seed = cfg['seed']
import cirmemo, gc
rows = []; last_layout = None
worlds = [('held', seed, seed + 1009 * k, m) for k in HELD for m in ('sampled', 'greedy')] + [('pilot', s, s, 'greedy') for s in PILOT]
for split, layout, cs, mode in worlds:
    if layout != last_layout:
        cirmemo.clear(); gc.collect(); last_layout = layout
    for name, a in actors.items():
        t0 = time.time()
        with torch.no_grad():
            torch.manual_seed(cs + 777)
            row, _ = collect_temporal('X', a, p, layout_seed=layout, cohort_seed=cs, prices=prices, device='cpu',
                                      greedy=mode == 'greedy', record=False)
        rows.append(dict(split=split, layout=layout, cohort_seed=cs, mode=mode, actor=name, **row, seconds=round(time.time() - t0)))
        print('E8 eval', split, cs, mode, name, row['timely_bytes'], row['scheduled_user_rbg_assignments'], flush=True)
        (OUT / 'e8_eval.json').write_text(json.dumps(rows, indent=1))
print('E8 done')
