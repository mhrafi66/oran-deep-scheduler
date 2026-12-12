"""Train 1LDS-PPO with PF-expert guidance in the temporal world (Kela et al., Appendix C, Algorithm 1).

One shared actor and critic learn from all 21 cells every TTI (centralized training, paper section 5c).

Per TTI and cell, the actor runs once per user layer (4 layers). One PPO transition is one layer's
joint 18-RBG decision: its probability is the product over RBGs, so 84 transitions per TTI. That is the
our reading of the paper (it does not say what one PPO sample is).

Reward of layer l, RBG m (paper): P * v_m at l = 0 and k * v_m later (k = 0.2). P = G / G_max, with G
the cell's geometric-mean PF-average throughput when the next TTI starts, and v_m = -1 when the PF
greedy search finds a better choice on that RBG. A layer's reward is the mean over its RBGs that had
a choice (``layer_rewards``).

Each update alternates (Algorithm 1):

1. PPO on the collected on-policy transitions, once at least M = 128 have been gathered: one epoch in
   mini-batches of 128 RBG decisions (7 layer decisions, 14 with the permuted copies). The mini-batch is
   counted in the paper's sample unit (1,512 samples per TTI = one per RBG decision), which gives the
   paper's ~12 gradient steps per TTI. One step per 128 layer decisions gave 24x fewer steps, and in
   our first attempt the actor had barely moved after 230 TTIs.
   - GAE runs per cell over the sequence (t, layer) with gamma = 0.95 and lambda = 0.9.
   - Advantages are normalized per batch.
   - Each sample gets N_PI candidate-permuted copies (paper's data augmentation).
2. After every PPO step: one critic step on the same mini-batch, then one JSD step on 128 PF-expert
   labels drawn from a 4,000-entry buffer of (state, mask, expert action).

Collection starts after the 100-TTI warm-up.

Paper hyperparameters (Table 5): actor lr 1e-4, critic lr 2e-4, Adam, 2 x 32 ReLU, clip 0.2, gamma 0.95,
1 epoch, M = 128, expert buffer 4,000.

Open choices (the paper gives no values):

- GAE lambda 0.9;
- entropy coefficient 0.01 (mean over RBG branches);
- JSD weight 1;
- expert batch 128;
- N_PI = 1;
- G_max = 10 Mbps;
- gradient-norm clip 0.5.

Usage::

    python scripts/train_nokia_ppo.py <out_dir>

Settings are environment variables with the names of docs/configuration.md, plus the training ones:

- world: ``TRAFFIC``, ``USERS``, ``FIDELITY``, ``HARQ_PROCESSES``, ``REPORT_PERIOD``, ``REPORT_AGE``,
  ``SPEED_KMH``, ``MU_MAX_UES``;
- training: ``DROP`` (training drop, default 100, disjoint from the evaluation drops 0-9),
  ``TRAIN_TTIS``, ``COLLECT_FROM``, ``SEED``, ``ENTROPY``, ``GAE_LAMBDA``, ``JSD_WEIGHT``, ``N_PI``,
  ``G_MAX_MBPS``.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from oran_scheduler.simulator.temporal_world import TemporalWorld
from oran_scheduler.rl.ppo_actor import OneLDSPPOActor, OneLDSPPOActorConfig
from oran_scheduler.rl.ppo_critic import OneLDSPPOCritic, OneLDSPPOCriticConfig
from oran_scheduler.rl.ppo_expert_buffer import PPOExpertBatch
from oran_scheduler.rl.ppo_expert_guidance import PPOExpertGuidanceConfig, compute_ppo_expert_guidance_loss
from oran_scheduler.rl.ppo_gae import PPOGAEConfig, compute_ppo_gae
from oran_scheduler.rl.ppo_loss import PPOLossConfig, compute_ppo_actor_loss, compute_ppo_critic_loss
from oran_scheduler.schedulers.nokia_1lds import (NO_ALLOCATION, NUM_CANDIDATES, OneLDSPolicy,
                                                        layer_rewards)
from oran_scheduler.simulator.scenario import TemporalProtocol
from oran_scheduler.simulator.fidelity import parse_fidelity

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
env = os.environ.get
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
CELLS = int(env('CELLS', '21'))            # active cells (smoke tests use fewer)
DROP = int(env('DROP', '100'))
TRAIN_TTIS = int(env('TRAIN_TTIS', '2000'))
COLLECT_FROM = int(env('COLLECT_FROM', '100'))
SEED = int(env('SEED', '0'))
ENTROPY = float(env('ENTROPY', '0.01'))
GAE_LAMBDA = float(env('GAE_LAMBDA', '0.9'))
JSD_WEIGHT = float(env('JSD_WEIGHT', '1.0'))
N_PI = int(env('N_PI', '1'))
G_MAX_MBPS = float(env('G_MAX_MBPS', '10'))
UPDATE_SIZE, EXPERT_CAPACITY, EXPERT_BATCH = 128, 4000, int(env('EXPERT_BATCH', '128'))
MINIBATCH_RBG = int(env('MINIBATCH_RBG', '128'))   # paper mini-batch, counted in RBG decisions
# PPO_MODE: 'joint' = one advantage per layer decision (reproduction default), 'rbg' = one reward,
# value and advantage per RBG decision (the paper's r_{m,l}; critic with 18 outputs), 'off' = JSD only.
PPO_MODE = env('PPO_MODE', 'joint')
if PPO_MODE not in ('joint', 'rbg', 'off'):
    raise ValueError(f'Unknown PPO_MODE {PPO_MODE!r}')
TTI_S = 0.0005
DEV = 'cuda:0'

torch.manual_seed(SEED)

protocol = TemporalProtocol(active_cells=CELLS, users=USERS, prbs=18, injection=TRAIN_TTIS, deadline=512, ack_delay=ACK_DELAY,
                            report_age=REPORT_AGE, report_period=REPORT_PERIOD, missing=.05, nmse_db=-20,
                            speed_kmh=SPEED, packet_bytes=128, arrival_probability=.35, traffic=TRAFFIC,
                            harq_processes=HARQ, xr_ues=XR_UES,
                            rlc_segmentation=RLC_SEGMENTATION)
world = TemporalWorld(protocol, layout_seed=27111901 + DROP, cohort_seed=91000 + DROP,
                      prices=torch.zeros(21, 43, dtype=torch.float64), version=0, device=DEV,
                      fidelity=parse_fidelity(FIDELITY), pf_buffer_aware=True, mu_max_ues=LAYERS,
                      radio_options=dict(channel_batching='ue', cache_ttis='auto'))
actor = OneLDSPPOActor(OneLDSPPOActorConfig()).to(DEV)
critic = (OneLDSPPOCritic(OneLDSPPOCriticConfig()) if PPO_MODE != 'rbg' else torch.nn.Sequential(
    torch.nn.Linear(410, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 18))
          ).to(DEV)
opt_actor = torch.optim.Adam(actor.parameters(), lr=1e-4)
opt_critic = torch.optim.Adam(critic.parameters(), lr=2e-4)
policy = OneLDSPolicy(actor, greedy=False)
gae_cfg = PPOGAEConfig(gae_lambda=GAE_LAMBDA, gamma=0.95)
loss_cfg = PPOLossConfig(entropy_coefficient=ENTROPY, entropy_reduction='mean')
jsd_cfg = PPOExpertGuidanceConfig(batch_size=EXPERT_BATCH, guidance_weight=JSD_WEIGHT, divergence_mode='true_jsd')
gen = torch.Generator(device='cpu').manual_seed(SEED + 7)

K = NUM_CANDIDATES
expert = dict(states=torch.zeros(EXPERT_CAPACITY, 410, device=DEV),
              masks=torch.zeros(EXPERT_CAPACITY, 18, K + 1, dtype=torch.bool, device=DEV),
              actions=torch.zeros(EXPERT_CAPACITY, 18, dtype=torch.long, device=DEV))
expert_n, expert_pos = 0, 0


def permute(states, masks, actions):
    """Shuffle each sample's candidate segments; remap the mask and the actions (paper: data augmentation)."""
    n = states.shape[0]
    perm = torch.stack([torch.randperm(K, generator=gen) for _ in range(n)]).to(DEV)   # new slot i <- old perm[i]
    inv = perm.argsort(1)
    seg = states.reshape(n, K, -1)
    states = seg.gather(1, perm[:, :, None].expand_as(seg)).reshape(n, -1)
    cand = masks[..., :K].gather(2, perm[:, None, :].expand(n, 18, K))
    masks = torch.cat([cand, masks[..., K:]], -1)
    actions = torch.where(actions < K, inv.gather(1, actions.clamp_max(K - 1)), actions)
    return states, masks, actions


def add_expert(rec):
    global expert_n, expert_pos
    s = rec.state
    for i in range(s.shape[0]):
        if not bool(rec.decided[i].any()):
            continue
        expert['states'][expert_pos] = s[i]
        expert['masks'][expert_pos] = rec.mask[i]
        expert['actions'][expert_pos] = rec.expert_actions[i]
        expert_pos = (expert_pos + 1) % EXPERT_CAPACITY
        expert_n = min(expert_n + 1, EXPERT_CAPACITY)


def update(ready):
    """One PPO step + one critic step + one JSD step on the TTIs in ``ready`` (each a dict of [C, L, ...])."""
    states = torch.stack([r['states'] for r in ready], 1)          # [C, T, L, 410]
    c_n, t_n, l_n = states.shape[:3]
    masks = torch.stack([r['masks'] for r in ready], 1).reshape(c_n, t_n * l_n, 18, K + 1)
    actions = torch.stack([r['actions'] for r in ready], 1).reshape(c_n, t_n * l_n, 18)
    logp = torch.stack([r['logp'] for r in ready], 1).reshape(c_n, t_n * l_n, 18)
    rewards = torch.stack([r['rewards'] for r in ready], 1).reshape(c_n, t_n * l_n)
    rbg_rewards = torch.stack([r['rbg_rewards'] for r in ready], 1).reshape(c_n, t_n * l_n, 18)
    decided = torch.stack([r['decided'] for r in ready], 1).reshape(c_n, t_n * l_n, 18)
    states = states.reshape(c_n, t_n * l_n, -1)
    with torch.no_grad():
        if PPO_MODE == 'rbg':
            # GAE per (cell, RBG) stream over (TTI, layer): each RBG decision has its own reward and value.
            values = critic(states.reshape(-1, 410)).reshape(c_n, t_n * l_n, 18)
            nxt = critic(ready[-1]['next_state'])
            adv = torch.zeros_like(values)
            last = torch.zeros(c_n, 18, device=DEV)
            for i in reversed(range(t_n * l_n)):
                delta = rbg_rewards[:, i] + 0.95 * nxt - values[:, i]
                last = delta + 0.95 * GAE_LAMBDA * last
                adv[:, i] = last
                nxt = values[:, i]
            ret = (adv + values).reshape(-1, 18)
            dec = decided.reshape(-1, 18)
            adv = adv.reshape(-1, 18)
            sel = adv[dec]
            adv = torch.where(dec, (adv - sel.mean()) / sel.std().clamp_min(1e-8), torch.zeros_like(adv))
        else:
            values = critic(states.reshape(-1, 410)).reshape(c_n, t_n * l_n)
            boot = critic(ready[-1]['next_state'])
            adv, ret = [], []
            for c in range(c_n):
                g = compute_ppo_gae(rewards=rewards[c], values=values[c], next_value=boot[c],
                                    terminated=torch.zeros(t_n * l_n, dtype=torch.bool, device=DEV), config=gae_cfg)
                adv.append(g.advantage)
                ret.append(g.target_return)
            adv, ret = torch.stack(adv).reshape(-1), torch.stack(ret).reshape(-1)
            adv = (adv - adv.mean()) / adv.std().clamp_min(1e-8)
            dec = decided.reshape(-1, 18)
    s, m, a, lp = states.reshape(-1, 410), masks.reshape(-1, 18, K + 1), actions.reshape(-1, 18), logp.reshape(-1, 18)
    if N_PI:
        parts = [(s, m, a, lp)]
        for _ in range(N_PI):
            ps, pm, pa = permute(s, m, a)
            with torch.no_grad():   # behaviour log-probability of the permuted sample under the current actor
                plp, _ = actor.evaluate_actions(state=ps, action_mask=pm, actions=pa)
            parts.append((ps, pm, pa, plp))
        s, m, a, lp = (torch.cat(x) for x in zip(*parts))
        rep = (N_PI + 1,) + (1,) * (adv.ndim - 1)
        adv, ret, dec = adv.repeat(*rep), ret.repeat(*rep), dec.repeat(N_PI + 1, 1)
    # One epoch over the batch in mini-batches of MINIBATCH_RBG RBG decisions of original data (the paper's
    # sample unit, so ~12 PPO steps per TTI over 21 cells); each PPO step is followed by a critic step and a
    # JSD step (Algorithm 1 alternates them).
    per_step = max(1, round(MINIBATCH_RBG / 18 * (N_PI + 1)))
    order = torch.randperm(s.shape[0], generator=gen).to(DEV)
    logs = []
    for lo in range(0, s.shape[0], per_step):
        b = order[lo:lo + per_step]
        if PPO_MODE == 'rbg':
            new_lp, ent = actor.evaluate_actions(state=s[b], action_mask=m[b], actions=a[b])
            ratio = (new_lp - lp[b]).exp()
            d = dec[b].float()
            surr = torch.min(ratio * adv[b], ratio.clamp(0.8, 1.2) * adv[b])
            entropy = ent.mean()
            loss = -(surr * d).sum() / d.sum().clamp_min(1) - ENTROPY * entropy
            closs = 0.5 * (((critic(s[b]) - ret[b]) ** 2) * d).sum() / d.sum().clamp_min(1)
        else:
            out = compute_ppo_actor_loss(actor=actor, state=s[b], action_mask=m[b], actions=a[b],
                                         old_log_prob_by_rbg=lp[b], old_joint_log_prob=lp[b].sum(-1),
                                         advantage=adv[b], config=loss_cfg)
            loss, entropy = out.loss, out.entropy_objective
            closs = compute_ppo_critic_loss(critic=critic, state=s[b], target_return=ret[b]).loss
        if PPO_MODE != 'off':
            opt_actor.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt_actor.step()
        opt_critic.zero_grad()
        closs.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        opt_critic.step()
        jl = float('nan')
        if expert_n >= EXPERT_BATCH:
            idx = torch.randint(expert_n, (EXPERT_BATCH,), generator=gen).to(DEV)
            es, em, ea = expert['states'][idx], expert['masks'][idx], expert['actions'][idx]
            if N_PI:
                es, em, ea = permute(es, em, ea)
            jd = compute_ppo_expert_guidance_loss(actor=actor, batch=PPOExpertBatch(
                states=es, expert_actions=ea, action_masks=em), config=jsd_cfg)
            opt_actor.zero_grad()
            jd.weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt_actor.step()
            jl = float(jd.raw_loss.detach())
        logs.append((float(loss.detach()), float(closs.detach()), jl, float(entropy.detach())))
    mean = lambda i: sum(x[i] for x in logs) / len(logs)
    return dict(actor_loss=mean(0), critic_loss=mean(1), jsd=mean(2), entropy=mean(3),
                samples=int(s.shape[0]), steps=len(logs))


def save(tag):
    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), tti=t, seed=SEED, drop=DROP,
                    traffic=TRAFFIC, layers=LAYERS), os.path.join(OUT, f'checkpoint_{tag}.pt'))


log = open(os.path.join(OUT, 'train_log.jsonl'), 'a')
config = dict(traffic=TRAFFIC, users=USERS, fidelity=FIDELITY, harq=HARQ, report_period=REPORT_PERIOD,
              report_age=REPORT_AGE, speed=SPEED, layers=LAYERS, drop=DROP, train_ttis=TRAIN_TTIS,
              collect_from=COLLECT_FROM, seed=SEED, entropy=ENTROPY, gae_lambda=GAE_LAMBDA, jsd_weight=JSD_WEIGHT,
              n_pi=N_PI, g_max_mbps=G_MAX_MBPS, update_size=UPDATE_SIZE, expert_batch=EXPERT_BATCH,
              minibatch_rbg=MINIBATCH_RBG, ppo_mode=PPO_MODE)
log.write(json.dumps(dict(config=config)) + '\n')
pending, ready, stats = None, [], []
t0 = time.time()
for t in range(TRAIN_TTIS):
    world.radio.publish(t)
    world.policy_step('LDS1', policy, greedy=False, record=False)
    cur = policy.last
    recs = cur['result'].layers
    g_mbps = cur['geomean_bytes_per_tti'].float() * 8 / TTI_S / 1e6
    if pending is not None and t - 1 >= COLLECT_FROM:
        p_ratio = (g_mbps / G_MAX_MBPS).clamp(max=1.0)
        prev = pending['result'].layers
        ready.append(dict(states=torch.stack([r.state for r in prev], 1),
                          masks=torch.stack([r.mask for r in prev], 1),
                          actions=torch.stack([r.actions for r in prev], 1),
                          logp=torch.stack([r.log_prob for r in prev], 1),
                          rewards=torch.stack([layer_rewards(r, l, p_ratio) for l, r in enumerate(prev)], 1),
                          rbg_rewards=torch.stack([(p_ratio[:, None] if l == 0 else 0.2) * r.indicator * r.decided
                                                   for l, r in enumerate(prev)], 1),
                          decided=torch.stack([r.decided for r in prev], 1),
                          next_state=recs[0].state))
    if t >= COLLECT_FROM:
        for r in recs:
            add_expert(r)
    pending = cur
    decided = torch.stack([r.decided for r in recs])
    agree = torch.stack([(r.actions == r.expert_actions) for r in recs])
    plus = torch.stack([r.indicator > 0 for r in recs])
    members = cur['result'].members
    used = (members >= 0).sum(-1)
    row = dict(tti=t, s=round(time.time() - t0, 1), geomean_mbps=round(float(g_mbps.log().mean().exp()), 3),
               expert_agree=round(float(agree[decided].float().mean()) if decided.any() else 1.0, 4),
               v_plus=round(float(plus[decided].float().mean()) if decided.any() else 1.0, 4),
               ues_per_used_rbg=round(float(used[used > 0].float().mean()) if (used > 0).any() else 0.0, 3),
               agree_by_layer=[round(float(agree[l][decided[l]].float().mean()), 3) if decided[l].any() else None
                               for l in range(LAYERS)])
    n_ready = sum(r['states'].shape[0] * r['states'].shape[1] for r in ready)
    if n_ready >= UPDATE_SIZE:
        row.update(update(ready))
        ready = []
    log.write(json.dumps(row) + '\n')
    if t % 10 == 0:
        log.flush()
        print(json.dumps(row), flush=True)
    if (t + 1) % 250 == 0:
        save(f'tti{t + 1}')
save('final')
print(f'done {time.time() - t0:.0f}s', flush=True)
