"""Train 1LDS-DSACD or 2LDS-SACD in the temporal world (Kela et al., Appendix D, Algorithm 2).

The paper's two off-policy learned schedulers:

- **1LDS-DSACD:** the 1LDS actor (410 -> 18 x 11) with distributional critics (16 quantiles per action,
  quantile Huber loss with kappa = 1). Entropy target factor beta = 0.999.
- **2LDS-SACD:** the 2LDS actor (81 -> 11, one pass per layer and RBG) with ordinary Q critics.
  beta = 0.4.

Both use discrete soft actor-critic (Christodoulou 2019): two critics, Q = min over the two (and the mean
over quantiles), and a learned temperature alpha. The entropy target is state-dependent:
H_bar(s) = -beta log(1 / |A(s)|), with |A(s)| the legal actions of that decision. Masks are stored in
replay; illegal actions get no probability.

One sample = one decision (cell, layer, RBG), as in the paper's 1,512 samples per TTI.

Reward (paper): the instantaneous PF-metric increment of the decision (the change of the RBG's PF sum),
normalized per cell and TTI by the largest increment on offer and clipped to [-1, 1]. "No allocation"
gets +1 if every legal UE would have lowered the PF sum, else -1 (``pf_increment_reward``).

gamma = 0, so each decision is a one-step problem and the critic regresses the reward directly. The
paper's soft-updated target critics (tau = 0.001) never enter the loss when gamma = 0, so none are kept.

Prioritized replay (paper):

- priority = mean |TD error| over the 2 critics and the quantiles, plus eps;
- sampling exponent omega = 0.5;
- importance weights annealed from 0.4 to 1 over training.

Paper hyperparameters (Table 5): mini-batch 32, actor and critic lr 1e-4, Adam, 2 x 32 ReLU, replay
21 x 1,000, 1 epoch per sample (gradient steps per TTI = new samples / 32). Collection starts after
TTI 100.

Open choices: initial alpha 1, alpha lr 1e-4, PER eps 1e-3, gradient clip 1 (critic hidden width 2 x 32 as
for the actor).

Usage::

    DESIGN=1LDS ALGO=DSACD python scripts/train_nokia_sac.py <out_dir>
    DESIGN=2LDS ALGO=SACD  python scripts/train_nokia_sac.py <out_dir>

World variables as ``train_nokia_ppo.py`` (TRAFFIC, USERS, FIDELITY, HARQ_PROCESSES, REPORT_PERIOD,
REPORT_AGE, SPEED_KMH, MU_MAX_UES, DROP, TRAIN_TTIS, COLLECT_FROM, SEED, CELLS).
"""
import json
import math
import os
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from oran_scheduler.simulator.temporal_world import TemporalWorld
from oran_scheduler.rl.ppo_actor import OneLDSPPOActor, OneLDSPPOActorConfig
from oran_scheduler.schedulers.nokia_1lds import OneLDSPolicy, pf_increment_reward
from oran_scheduler.schedulers.nokia_2lds import TWO_LDS_STATE_SIZE, TwoLDSActor, TwoLDSPolicy
from oran_scheduler.simulator.scenario import TemporalProtocol
from oran_scheduler.simulator.fidelity import parse_fidelity

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
env = os.environ.get
DESIGN = env('DESIGN', '1LDS')
ALGO = env('ALGO', 'DSACD' if DESIGN == '1LDS' else 'SACD')
if DESIGN not in ('1LDS', '2LDS') or ALGO not in ('SACD', 'DSACD'):
    raise ValueError('DESIGN must be 1LDS/2LDS and ALGO SACD/DSACD')
TRAFFIC = env('TRAFFIC', 'nokia_train')
XR_UES = int(env('XR_UES', '0'))          # deadline_v1: XR UEs per cell
USERS = int(env('USERS', '20'))
FIDELITY = env('FIDELITY', 'system_level')
HARQ = int(env('HARQ_PROCESSES', '8'))
ACK_DELAY = int(env('ACK_DELAY', '4'))           # HARQ feedback delay in TTIs
RLC_SEGMENTATION = env('RLC_SEGMENTATION', '1') == '1'   # several segments of one packet in flight
REPORT_PERIOD, REPORT_AGE = int(env('REPORT_PERIOD', '10')), int(env('REPORT_AGE', '4'))
SPEED = float(env('SPEED_KMH', '30'))
LAYERS = int(env('MU_MAX_UES', '4'))
CELLS = int(env('CELLS', '21'))
DROP = int(env('DROP', '100'))
TRAIN_TTIS = int(env('TRAIN_TTIS', '2000'))
COLLECT_FROM = int(env('COLLECT_FROM', '100'))
SEED = int(env('SEED', '0'))
BETA = float(env('ENTROPY_BETA', '0.999' if DESIGN == '1LDS' else '0.4'))
QUANTILES = 16 if ALGO == 'DSACD' else 1
BATCH, LR, CAPACITY, OMEGA, PER_EPS = 32, 1e-4, 21 * 1000, 0.5, 1e-3
TTI_S, DEV, K = 0.0005, 'cuda:0', 10
BRANCHES = 18 if DESIGN == '1LDS' else 1
STATE = 410 if DESIGN == '1LDS' else TWO_LDS_STATE_SIZE

torch.manual_seed(SEED)
gen = torch.Generator(device=DEV).manual_seed(SEED + 11)
protocol = TemporalProtocol(active_cells=CELLS, users=USERS, prbs=18, injection=TRAIN_TTIS, deadline=512, ack_delay=ACK_DELAY,
                            report_age=REPORT_AGE, report_period=REPORT_PERIOD, missing=.05, nmse_db=-20,
                            speed_kmh=SPEED, packet_bytes=128, arrival_probability=.35, traffic=TRAFFIC,
                            harq_processes=HARQ, xr_ues=XR_UES,
                            rlc_segmentation=RLC_SEGMENTATION)
world = TemporalWorld(protocol, layout_seed=27111901 + DROP, cohort_seed=91000 + DROP,
                      prices=torch.zeros(21, 43, dtype=torch.float64), version=0, device=DEV,
                      fidelity=parse_fidelity(FIDELITY), pf_buffer_aware=True, mu_max_ues=LAYERS,
                      radio_options=dict(channel_batching='ue', cache_ttis='auto'))


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, n_out))


if DESIGN == '1LDS':
    actor = OneLDSPPOActor(OneLDSPPOActorConfig()).to(DEV)
    policy = OneLDSPolicy(actor, greedy=False, with_expert=False)
else:
    actor = TwoLDSActor().to(DEV)
    policy = TwoLDSPolicy(actor, greedy=False)
critics = nn.ModuleList([mlp(STATE, BRANCHES * 11 * QUANTILES) for _ in range(2)]).to(DEV)
log_alpha = torch.zeros((), device=DEV, requires_grad=True)
opt_actor = torch.optim.Adam(actor.parameters(), lr=LR)
opt_critic = torch.optim.Adam(critics.parameters(), lr=LR)
opt_alpha = torch.optim.Adam([log_alpha], lr=LR)
taus = (torch.arange(QUANTILES, device=DEV, dtype=torch.float32) + 0.5) / QUANTILES

replay = dict(state=torch.zeros(CAPACITY, STATE, device=DEV), branch=torch.zeros(CAPACITY, dtype=torch.long, device=DEV),
              mask=torch.zeros(CAPACITY, 11, dtype=torch.bool, device=DEV),
              action=torch.zeros(CAPACITY, dtype=torch.long, device=DEV), reward=torch.zeros(CAPACITY, device=DEV),
              prio=torch.zeros(CAPACITY, device=DEV))
filled, pos = 0, 0


def store(state, branch, mask, action, reward):
    """Append N samples (ring buffer); new samples get the current maximum priority."""
    global filled, pos
    n = state.shape[0]
    if n == 0:
        return
    top = float(replay['prio'][:filled].max()) if filled else 1.0
    idx = (pos + torch.arange(n, device=DEV)) % CAPACITY
    for key, val in (('state', state), ('branch', branch), ('mask', mask), ('action', action), ('reward', reward)):
        replay[key][idx] = val
    replay['prio'][idx] = top
    pos = (pos + n) % CAPACITY
    filled = min(filled + n, CAPACITY)


def branch_q(net, s, br):
    out = net(s).view(s.shape[0], BRANCHES, 11, QUANTILES)
    return out[torch.arange(s.shape[0], device=DEV), br]                          # [B, 11, Nq]


def branch_logits(s, br):
    if DESIGN == '1LDS':
        return actor(s)[torch.arange(s.shape[0], device=DEV), br]                 # [B, 11]
    return actor(s)


def train_step(is_beta):
    probs = replay['prio'][:filled] ** OMEGA
    idx = torch.multinomial(probs / probs.sum(), BATCH, replacement=True, generator=gen)
    w = (filled * probs[idx] / probs.sum()) ** (-is_beta)
    w = w / w.max()
    s, br, mk, a, r = (replay[k][idx] for k in ('state', 'branch', 'mask', 'action', 'reward'))
    rows = torch.arange(BATCH, device=DEV)
    qs = [branch_q(net, s, br) for net in critics]
    losses, tds = [], []
    for q in qs:
        theta = q[rows, a]                                                        # [B, Nq]
        u = r[:, None] - theta
        if QUANTILES == 1:
            per = 0.5 * u[:, 0] ** 2
        else:                                                                     # quantile Huber, kappa = 1
            huber = torch.where(u.abs() <= 1, 0.5 * u ** 2, u.abs() - 0.5)
            per = ((taus - (u.detach() < 0).float()).abs() * huber).mean(1)
        losses.append((w * per).mean())
        tds.append(u.detach().abs().mean(1))
    closs = losses[0] + losses[1]
    opt_critic.zero_grad()
    closs.backward()
    torch.nn.utils.clip_grad_norm_(critics.parameters(), 1.0)
    opt_critic.step()
    replay['prio'][idx] = (tds[0] + tds[1]) / 2 + PER_EPS
    # Actor: minimize sum_a pi (alpha log pi - Q), Q = min over critics of the quantile mean.
    q = torch.minimum(qs[0].mean(-1), qs[1].mean(-1)).detach()
    logits = branch_logits(s, br).masked_fill(~mk, -1e9)
    logp = torch.log_softmax(logits, -1)
    p = logp.exp()
    alpha = log_alpha.exp().detach()
    aloss = (p * (alpha * logp - q) * mk).sum(-1).mean()
    opt_actor.zero_grad()
    aloss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    opt_actor.step()
    entropy = -(p * logp * mk).sum(-1).detach()
    target = BETA * mk.sum(-1).float().log()
    alpha_loss = (log_alpha.exp() * (entropy - target)).mean()
    opt_alpha.zero_grad()
    alpha_loss.backward()
    opt_alpha.step()
    return float(closs), float(aloss), float(entropy.mean()), float(target.mean())


def samples_of(last):
    """Decided decisions of one TTI as replay samples (state, branch, mask, action, reward)."""
    res = last['result']
    if DESIGN == '1LDS':
        gain = torch.stack([r.gain for r in res.layers], 1)                       # [C, L, 18, 11]
        mask = torch.stack([r.mask for r in res.layers], 1)
        act = torch.stack([r.actions for r in res.layers], 1)                     # [C, L, 18]
        dec = torch.stack([r.decided for r in res.layers], 1)
        state = torch.stack([r.state for r in res.layers], 1)                     # [C, L, 410]
        reward = pf_increment_reward(gain, mask, act, dec, cell_dims=1)
        c, l, m = dec.nonzero(as_tuple=True)
        return state[c, l], m, mask[c, l, m], act[c, l, m], reward[c, l, m], act, dec
    reward = pf_increment_reward(res.gain, res.mask, res.actions, res.decided, cell_dims=1)
    c, l, m = res.decided.nonzero(as_tuple=True)
    return (res.state[c, l, m], torch.zeros_like(m), res.mask[c, l, m], res.actions[c, l, m], reward[c, l, m],
            res.actions, res.decided)


def save(tag, t):
    torch.save(dict(actor=actor.state_dict(), critics=critics.state_dict(), log_alpha=float(log_alpha), tti=t,
                    seed=SEED, drop=DROP, design=DESIGN, algo=ALGO, traffic=TRAFFIC, layers=LAYERS),
               os.path.join(OUT, f'checkpoint_{tag}.pt'))


log = open(os.path.join(OUT, 'train_log.jsonl'), 'a')
log.write(json.dumps(dict(config=dict(design=DESIGN, algo=ALGO, beta=BETA, quantiles=QUANTILES, traffic=TRAFFIC,
                                      users=USERS, fidelity=FIDELITY, harq=HARQ, layers=LAYERS, drop=DROP,
                                      train_ttis=TRAIN_TTIS, collect_from=COLLECT_FROM, seed=SEED, batch=BATCH,
                                      lr=LR, capacity=CAPACITY, omega=OMEGA))) + '\n')
arch = 'LDS1' if DESIGN == '1LDS' else 'LDS2'
credit = 0.0
t0 = time.time()
for t in range(TRAIN_TTIS):
    world.radio.publish(t)
    world.policy_step(arch, policy, greedy=False, record=False)
    last = policy.last
    s, br, mk, a, r, all_act, all_dec = samples_of(last)
    members = last['result'].members
    used = (members >= 0).sum(-1)
    g_mbps = last['geomean_bytes_per_tti'].float() * 8 / TTI_S / 1e6
    row = dict(tti=t, s=round(time.time() - t0, 1), geomean_mbps=round(float(g_mbps.log().mean().exp()), 3),
               ues_per_used_rbg=round(float(used[used > 0].float().mean()) if (used > 0).any() else 0.0, 3),
               reward=round(float(r.mean()) if r.numel() else 0.0, 4),
               no_alloc=round(float((all_act[all_dec] == K).float().mean()) if all_dec.any() else 0.0, 4))
    if t >= COLLECT_FROM:
        store(s, br, mk, a, r)
        credit += s.shape[0] / BATCH                     # 1 epoch per sample
        steps = int(credit)
        credit -= steps
        if filled >= BATCH and steps:
            is_beta = 0.4 + 0.6 * (t - COLLECT_FROM) / max(1, TRAIN_TTIS - COLLECT_FROM)
            out = [train_step(is_beta) for _ in range(steps)]
            row.update(critic_loss=round(sum(o[0] for o in out) / steps, 5), actor_loss=round(sum(o[1] for o in out) / steps, 5),
                       entropy=round(sum(o[2] for o in out) / steps, 4), entropy_target=round(out[-1][3], 4),
                       alpha=round(float(log_alpha.exp()), 5), steps=steps)
    log.write(json.dumps(row) + '\n')
    if t % 10 == 0:
        log.flush()
        print(json.dumps(row), flush=True)
    if (t + 1) % 250 == 0:
        save(f'tti{t + 1}', t)
save('final', TRAIN_TTIS - 1)
print(f'done {time.time() - t0:.0f}s', flush=True)
