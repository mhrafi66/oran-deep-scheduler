"""E7: credit-assignment chain and decision-level estimator comparison on E6 cohorts (initial actor, same layout).

Pass 1: per cohort, Lagrangian decomposition (verified against the trajectory feedback), lag structure, native advantages.
Pass 2: per cohort and estimator, the first-epoch policy-gradient direction (ratio 1, no entropy), per parameter group and
per decision kind. Output: JSON with agreement statistics; gradients saved to an .pt file.
"""
import sys, json, math, itertools, time
sys.path.insert(0, '/home/claude/x2/scratch')
import xh
root = xh.setup(sys.argv[1], memo=False)
import torch, xenv
from pathlib import Path
import xcredit as XC
from oran_scheduler.rl.portfolio.prefix_training import freeze_prefix_batch
from oran_scheduler.rl.portfolio.physical_returns import completed_cohort_targets
from oran_scheduler.rl.portfolio.x_evidence_gate import sign_flip_agreement

E6 = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
LAG = int(sys.argv[4]) if len(sys.argv) > 4 else 2
cfg = xenv.config(root); learner = xenv.fresh_learner(cfg)
init = torch.load(E6 / 'initial_learner.pt', weights_only=False)
learner.actor.load_state_dict(init['actor']); learner.critic.load_state_dict(init['critic'])
actor = learner.actor; critic = learner.critic.eval()
files = sorted(E6.glob('cohort_*.pt'))
K = len(files); A = 2; T = 16
names = [n for n, _ in actor.named_parameters()]
params = [p for _, p in actor.named_parameters()]
def group(n):
    if n in ('head.goal_stop', 'head.goal_stop_embedding'): return 'goal_stop'
    if n == 'residual_decoder.stop': return 'residual_stop'
    if n.startswith('head.encoder'): return 'encoder'
    if n.startswith('head.bundle'): return 'bundle'
    if n.startswith('head.'): return 'goal'
    return 'residual'
sizes = [p.numel() for p in params]
offs = [0]
for s in sizes: offs.append(offs[-1] + s)
GROUPS = sorted(set(group(n) for n in names))
gidx = {g: torch.cat([torch.arange(offs[i], offs[i + 1]) for i, n in enumerate(names) if group(n) == g]) for g in GROUPS}

# ---------------- pass 1 ----------------
summ = []; D_all = []; E_all = []; Du_all = []; W_all = []; nat_all = []; inc_all = []; tim_all = []
for f in files:
    d = torch.load(f, weights_only=False); xh.upgrade_legacy(d['traj'])
    traj, frames, ex, prices = d['traj'], d['frames'], d['extras'], d['prices']
    D, E, Du = XC.lagrangian_parts(ex, prices, A)
    fb = traj.physical_feedback.double()  # [T,21,44]
    Lcell = fb[:, :A, 0] - (fb[:, :A, 1:] * prices.double()[None, :A]).sum(-1)
    err = float((Lcell - (D + E)).abs().max())
    tgt = completed_cohort_targets(traj, prices)
    W = tgt.world_returns.double()  # [T] mean over 21 cells
    batch = freeze_prefix_batch(traj, frames, critic, prices, trace_lambda=cfg['gae_lambda'])
    nat = {k: v / batch.advantage_scale for k, v in batch.advantages.items()}
    D_all.append(D); E_all.append(E); Du_all.append(Du); W_all.append(W); nat_all.append(nat)
    inc_all.append(ex['incidence'].sum(2).double()); tim_all.append(ex['timely'].double())
    summ.append(dict(k=d['k'], row=d['row'], decomposition_max_error=err, advantage_scale=batch.advantage_scale,
                     critic_start_absmax=float(batch.initial_values.abs().max()),
                     world_return_t0=float(W[0]), action_part_total=float(D.sum()), exogenous_part_total=float(E.sum())))
    print('P1', d['k'], f"err={err:.2e} scale={batch.advantage_scale:.4g} W0={float(W[0]):.4g} D={float(D.sum()):.4g} E={float(E.sum()):.4g}", flush=True)
    del d, traj, frames, batch

D_all = torch.stack(D_all); E_all = torch.stack(E_all); Du_all = torch.stack(Du_all); W_all = torch.stack(W_all)
INC = torch.stack(inc_all); TIM = torch.stack(tim_all)  # [K,T,A,40]
# lag structure: corr( RBGs allocated to UE u at t , timely bytes of u at t+k )
lag = {}
for k in range(0, 5):
    x = INC[:, :T - k].reshape(-1); y = TIM[:, k:].reshape(-1)
    lag[k] = float(torch.corrcoef(torch.stack((x, y)))[0, 1])
# variance anatomy of the native advantage (one value per (cohort,t), shared by every decision of both cells)
nat_t = torch.tensor([[sum(v for (t, c, j), v in nat_all[k].items() if t == tt) / max(1, sum(1 for (t, c, j) in nat_all[k] if t == tt))
                       for tt in range(T)] for k in range(K)])
tt = torch.arange(T, dtype=torch.float64).repeat(K, 1)
mask = torch.tensor([[any(t == x for (t, c, j) in nat_all[k]) for x in range(T)] for k in range(K)])
v = nat_t[mask]; time_mean = torch.stack([nat_t[:, x][mask[:, x]].mean() if mask[:, x].any() else torch.tensor(0.) for x in range(T)])
explained_by_time = 1 - float(((nat_t - time_mean[None])[mask]).var() / v.var())
Wn = W_all * 21  # world mean * 21 = sum over cells
anatomy = dict(native_adv_mean=float(v.mean()), native_adv_sd=float(v.std()), fraction_of_variance_explained_by_tti_index=explained_by_time,
               world_return_to_go_by_t=[float(W_all[:, x].mean()) for x in range(T)],
               exogenous_share_of_return_variance=float(XC.to_go(E_all.sum(-1).transpose(0, 1)).transpose(0, 1).var() /
                                                        XC.to_go((D_all + E_all).sum(-1).transpose(0, 1)).transpose(0, 1).var()),
               timely_packets_per_cohort=[r['row']['timely_bytes'] / 128 for r in summ])
print('ANATOMY', json.dumps(anatomy)[:600], '\nLAG', lag, flush=True)

# ---------------- estimators (per cohort k, per decision) ----------------
def loo(x):  # x [K,...] -> x - mean over other cohorts
    return x - (x.sum(0, keepdim=True) - x) / (K - 1)
Cg = loo(torch.stack([XC.to_go(D_all[k]) for k in range(K)]))                     # [K,T,A] cell action return from t
def shift(x, s):
    out = torch.zeros_like(x)
    if s < x.shape[1]: out[:, :x.shape[1] - s] = x[:, s:]
    return out
CdRaw = shift(torch.stack([XC.to_go(D_all[k]) for k in range(K)]), LAG); Cd = loo(CdRaw)
Wc = loo(W_all)                                                                    # [K,T]
UdRaw = shift(torch.stack([XC.to_go(Du_all[k]) for k in range(K)]), LAG); Ud = loo(UdRaw)   # [K,T,A,40]
ImRaw = shift(D_all, LAG); Im = loo(ImRaw)                                          # immediate cell reward at t+LAG
IuRaw = shift(Du_all, LAG); Iu = loo(IuRaw)
HQ = torch.zeros_like(Du_all)
for kk in (1, 3, 5):
    HQ[:, :T - kk] += Du_all[:, kk:]
Hq = loo(HQ)                                                                        # per-UE completions of this TB's HARQ chain
CH = torch.zeros_like(D_all)
for kk in (1, 3, 5):
    CH[:, :T - kk] += D_all[:, kk:]
Ch = loo(CH)
EST = ['cell_immediate', 'cell_harq']

def adv(name, k, t, c, dec, j, band_users):
    kind = dec[0]; ue = dec[-1]
    if name == 'native': return nat_all[k].get((t, c, j), 0.)
    if name == 'world_time_centered': return float(Wc[k, t])
    if name == 'cell_from_t': return float(Cg[k, t, c])
    if name == 'cell_causal': return float(Cd[k, t, c])
    if name == 'cell_immediate': return float(Im[k, t, c])
    if name in ('ue_causal', 'ue_immediate'):
        src = Ud if name == 'ue_causal' else Iu
        if kind == 'band':
            us = band_users[dec[2]]
            return float(sum(src[k, t, c, u] for u in us)) if us else 0.
        return float(src[k, t, c, ue]) if ue >= 0 else float((Cd if name == 'ue_causal' else Im)[k, t, c])
    if name == 'cell_harq':
        return float(Ch[k, t, c])
    if name in ('ue_pick_causal', 'ue_pick_harq'):
        src = Ud if name == 'ue_pick_causal' else Hq
        return float(src[k, t, c, ue]) if ue >= 0 else 0.
    if name == 'ue_band_harq':
        if kind == 'band':
            return float(Hq[k, t, c, ue]) if ue >= 0 else float(sum(Hq[k, t, c, u] for u in band_users[dec[2]]))
        return float(Hq[k, t, c, ue]) if ue >= 0 else 0.
    if name == 'ue_band_causal':
        if kind == 'band':
            return float(Ud[k, t, c, ue]) if ue >= 0 else float(sum(Ud[k, t, c, u] for u in band_users[dec[2]]))
        return float(Ud[k, t, c, ue]) if ue >= 0 else float(Cd[k, t, c])
    raise KeyError(name)

KINDS = ('goal', 'bundle', 'band')
grads = {e: {kd: [] for kd in KINDS + ('all',)} for e in EST}
dec_counts = []
t0 = time.time()
for ki, f in enumerate(files):
    d = torch.load(f, weights_only=False); xh.upgrade_legacy(d['traj'])
    traj = d['traj']; inc = d['extras']['incidence']
    acc = {e: {kd: torch.zeros(offs[-1], dtype=torch.float64) for kd in KINDS} for e in EST}
    counts = {kd: 0 for kd in KINDS}
    for rec in traj.records:
        t = rec.tti_index
        for c, snap in sorted(rec.actors.items()):
            live, blp, bent, blegal = XC.replay(actor, snap)
            decs = XC.decisions(snap, blegal)
            band_users = {b: [u for u in range(40) if bool(inc[t, c, b, u])] for b in range(18)}
            terms = {e: {kd: [] for kd in KINDS} for e in EST}
            for dec in decs:
                if dec[0] == 'goal': j, lp = 2 * dec[1], live.component_logps[2 * dec[1]]
                elif dec[0] == 'bundle': j, lp = 2 * dec[1] + 1, live.component_logps[2 * dec[1] + 1]
                else: j, lp = 8 + dec[1], blp[dec[1], dec[2]]
                counts[dec[0]] += 1
                for e in EST:
                    terms[e][dec[0]].append(adv(e, ki, t, c, dec, j, band_users) * lp)
            for e in EST:
                for kd in KINDS:
                    if terms[e][kd]:
                        loss = -torch.stack(terms[e][kd]).sum() / T
                        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                        acc[e][kd] += torch.cat([(g if g is not None else torch.zeros_like(p)).detach().double().flatten()
                                                  for g, p in zip(gs, params)])
    for e in EST:
        for kd in KINDS:
            grads[e][kd].append(acc[e][kd])
        grads[e]['all'].append(sum(acc[e][kd] for kd in KINDS))
    dec_counts.append(counts)
    print('P2', d['k'], counts, round(time.time() - t0), flush=True)
    del d, traj

def agree(gs):
    G = torch.stack(gs); n = G.norm(dim=1)
    if bool((n == 0).any()): return dict(zero=True)
    U = G / n[:, None]; C = U @ U.T; iu = torch.triu_indices(len(gs), len(gs), 1)
    cos = C[iu[0], iu[1]]
    out = dict(mean_cos=float(cos.mean()), sd_cos=float(cos.std()), min_cos=float(cos.min()), max_cos=float(cos.max()))
    for name, idx in (('block_a', range(0, 6)), ('block_b', range(6, 12))):
        if max(idx) < len(gs):
            out[f'p_{name}'] = sign_flip_agreement([gs[i] for i in idx])['p_value']
    if len(gs) <= 12:
        out['p_all'] = sign_flip_agreement(gs)['p_value']
    m = G.mean(0); Kn = len(gs)
    # unbiased ||E g||^2 and per-cohort noise tr(Sigma)
    s2 = float(((G - m) ** 2).sum() / (Kn - 1)); mu2 = float(m.dot(m)) - s2 / Kn
    out['snr_per_cohort'] = mu2 / s2
    return out

res = dict(lag=LAG, lag_correlation=lag, anatomy=anatomy, cohorts=summ, decision_counts=dec_counts, agreement={})
for e in EST:
    res['agreement'][e] = {}
    for kd in KINDS + ('all',):
        res['agreement'][e][kd] = agree(grads[e][kd])
    res['agreement'][e]['by_group'] = {g: agree([x[gidx[g]] for x in grads[e]['all']]) for g in GROUPS}
torch.save(dict(grads=grads, groups={g: v for g, v in gidx.items()}), OUT / 'e7d_grads.pt')
(OUT / 'e7d.json').write_text(json.dumps(res, indent=1))
for e in EST:
    a = res['agreement'][e]['all']
    print(f"{e:22s} cos={a['mean_cos']:+.3f}±{a['sd_cos']:.3f} pA={a.get('p_block_a')} pB={a.get('p_block_b')} p12={a.get('p_all')} snr={a['snr_per_cohort']:+.4f} | " +
          ' '.join(f"{kd}:{res['agreement'][e][kd].get('mean_cos', float('nan')):+.2f}" for kd in KINDS), flush=True)
