"""X evidence-gated native PPO: move the actor only along a policy-gradient direction that independent cohorts agree on.

Diagnosis (ROOT_CAUSE.md, experiments E1/E1b/E2). With the same initial actor, critic, physical world and duals, eight
behavior-sampling replicates of the first native PPO update moved the mean residual STOP margin of a fixed 32-state panel
by -0.0002 +/- 0.0095 (5 of 8 toward STOP); centering the advantages or using a random unscaled critic left the spread
unchanged. Across six replicates the first-epoch PPO gradients had mean pairwise cosine -0.14 (sd 0.50), and the unbiased
estimate of signal power over noise power per 16-TTI cohort was <= 0. Each accepted Adam step nevertheless moves every
STOP logit coherently by ~0.005 (one shared residual STOP vector and scorer serve all bands; one STOP embedding all goal
calls), which is the size of the greedy margins. Greedy service therefore drifts with the sampling noise, and the drift
can empty every greedy decision (historical CUDA) or cut delivery (canonical CPU candidate) without any learning signal.

Repair. Collect the cohorts of one gate block under the unchanged policy. For each cohort compute the gradient of the
native first-epoch PPO objective (ratio 1, the gradient PPO's first step follows, entropy term included). If the unit
directions of those per-cohort gradients agree beyond what an exact sign-flip test allows at level alpha, apply the
native clipped PPO epochs to the pooled on-policy block (same clip, entropy, trust guards, Adam). Otherwise leave the
actor and its optimizer untouched. The critic is fitted every cohort exactly as before. Nothing about STOP, masks,
likelihoods, rewards, the PHY or the deployed greedy decoder changes. Within-cohort split-half agreement is NOT used:
TTIs of one cohort share overlapping lambda-returns and queue states, and E2 found high within-cohort agreement
(cosine 0.3-0.5) for replicates whose updates pointed in opposite directions.

Null hypothesis of the test: the per-cohort gradients are independent and symmetric about zero (no expected update
direction). Cohorts of a block are collected with different cohort seeds under the same policy, so independence holds
given the policy; symmetry is an approximation (documented in ROOT_CAUSE.md).
"""
from __future__ import annotations
from dataclasses import dataclass
import copy
import math
import torch
from .prefix_training import replay_components
from .campaign_contract import X_GATE_STATISTIC as STATISTIC, validate_x_update_gate


@dataclass(frozen=True)
class XUpdateGate:
    block_cohorts: int
    alpha: float
    statistic: str = STATISTIC

    @classmethod
    def from_config(cls, raw):
        validate_x_update_gate(raw)
        return cls(raw['block_cohorts'], float(raw['alpha']), raw['statistic'])


def surrogate_gradient(actor, batch, *, entropy_coefficient):
    """Gradient of the native first-epoch PPO objective (ratio 1) for one frozen cohort, flattened float64 on CPU.

    Identical terms to prefix_ppo_epochs: per genuine component advantage / cohort scale, clipped surrogate (inactive at
    ratio 1), entropy bonus, divided by the cohort's physical TTIs."""
    params = [p for p in actor.parameters() if p.requires_grad]
    device = params[0].device
    grads = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    clip = .1
    for record in batch.trajectory.records:
        for c, snap in sorted(record.actors.items()):
            new, entropy = replay_components(actor, snap)
            mask = snap.genuine.to(device)
            if not bool(mask.any()):
                continue
            old = snap.old_components.to(new)
            a = new.new_tensor([batch.advantages.get((record.tti_index, c, j), 0.) / batch.advantage_scale
                                for j in range(len(new))])
            ratio = (new - old).exp()
            loss = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * mask).sum()
            loss = (loss - entropy_coefficient * (entropy * mask).sum()) / len(batch.frames)
            if not loss.requires_grad:
                continue
            for acc, g in zip(grads, torch.autograd.grad(loss, params, allow_unused=True)):
                if g is not None:
                    acc += g.double()
    return torch.cat([g.flatten() for g in grads]).cpu()


def sign_flip_agreement(gradients):
    """Exact sign-flip test of direction agreement across independent per-cohort gradients.

    T(s) = || sum_k s_k g_k / ||g_k|| ||^2 over all sign patterns s with s_0 = +1 (T is invariant to s -> -s).
    p = fraction of patterns with T(s) >= T(observed); the observed pattern is included."""
    K = len(gradients)
    if K < 2:
        raise ValueError('Direction agreement needs at least two independent cohorts')
    norms = torch.stack([g.double().norm() for g in gradients])
    if not bool(torch.isfinite(norms).all()) or bool((norms <= 0).any()):
        raise ValueError('Each cohort needs a finite nonzero policy gradient')
    units = torch.stack([g.double() / n for g, n in zip(gradients, norms)])
    gram = units @ units.T
    observed = float(gram.sum())
    patterns = torch.tensor([[1.] + [1. if (bits >> i) & 1 else -1. for i in range(K - 1)]
                             for bits in range(2 ** (K - 1))], dtype=torch.float64)
    values = ((patterns @ gram) * patterns).sum(-1)
    p_value = float((values >= observed - 1e-12 * max(1., abs(observed))).double().mean())
    off = gram[~torch.eye(K, dtype=torch.bool)]
    return dict(statistic=STATISTIC, cohorts=K, observed=observed, p_value=p_value, patterns=int(patterns.shape[0]),
                mean_pairwise_cosine=float(off.mean()), min_pairwise_cosine=float(off.min()),
                max_pairwise_cosine=float(off.max()), gradient_norms=[float(n) for n in norms])


def pooled_prefix_ppo_epochs(actor, reference, optimizer, batches, *, epochs=4, clip=.1, entropy_coefficient=.001,
                             max_log_ratio=.2, max_grad_norm=1.):
    """prefix_ppo_epochs over several on-policy cohorts of one gate block.

    Each cohort keeps its own frozen advantage scale; the loss divisor is the total number of physical TTIs; the trust
    guards (maximum genuine log ratio, sampled conditional KL per physical TTI times 21 cells) are the native ones
    evaluated over the pooled block. With one batch this is prefix_ppo_epochs exactly (tested)."""
    if epochs not in range(1, 5) or not 0 < clip < 1 or entropy_coefficient < 0 or not batches:
        raise ValueError('Invalid pooled prefix PPO configuration')
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError('Frozen generating actor required')
    device = next(actor.parameters()).device
    frames = sum(len(b.frames) for b in batches)
    entries = [(b, r.tti_index, c, s) for b in batches for r in b.trajectory.records for c, s in sorted(r.actors.items())]
    max_behavior_error = 0.
    with torch.no_grad():
        for _, _, _, snap in entries:
            old, _ = replay_components(reference, snap)
            max_behavior_error = max(max_behavior_error, float((old.cpu().double() - snap.old_components.double()).abs().max()))
            if not torch.allclose(old.cpu().double(), snap.old_components.double(), atol=2e-4, rtol=2e-5):
                raise ValueError('Reference does not reproduce generating likelihood')
    reports = []
    for epoch in range(epochs):
        before = copy.deepcopy(actor.state_dict()); opt_before = copy.deepcopy(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for batch, t, c, snap in entries:
            new, entropy = replay_components(actor, snap)
            old = snap.old_components.to(new)
            mask = snap.genuine.to(device)
            delta = new - old
            if not torch.isfinite(delta).all() or (bool(mask.any()) and float(delta[mask].abs().max()) > max_log_ratio):
                optimizer.zero_grad(set_to_none=True)
                return reports + [dict(epoch=epoch, accepted=False, reason='pre-update trust guard')]
            a = new.new_tensor([batch.advantages.get((t, c, j), 0.) / batch.advantage_scale for j in range(len(new))])
            ratio = delta.exp()
            loss = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * mask).sum()
            loss = (loss - entropy_coefficient * (entropy * mask).sum()) / frames
            if not bool(torch.isfinite(entropy).all()) or not bool(torch.isfinite(loss)):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError('Nonfinite prefix entropy/objective')
            if loss.requires_grad:
                loss.backward()
            total += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
        if not torch.isfinite(norm) or float(norm) <= 0:
            optimizer.zero_grad(set_to_none=True)
            raise ValueError('No finite actor gradient')
        optimizer.step()
        try:
            with torch.no_grad():
                if any(not bool(torch.isfinite(p).all()) for p in actor.parameters()):
                    raise FloatingPointError('Nonfinite updated policy parameter')
                drift = 0.; world_kl = 0.
                for _, _, _, snap in entries:
                    new, entropy = replay_components(actor, snap)
                    if not bool(torch.isfinite(new).all()) or not bool(torch.isfinite(entropy).all()):
                        raise FloatingPointError('Nonfinite updated native policy')
                    mask = snap.genuine.to(device)
                    if bool(mask.any()):
                        log_ratio = (new - snap.old_components.to(new))[mask]
                        world_kl += float((log_ratio.exp() - 1 - log_ratio).sum()) / frames
                        drift = max(drift, float(log_ratio.abs().max()))
        except Exception:
            actor.load_state_dict(before); optimizer.load_state_dict(opt_before)
            raise
        accepted = math.isfinite(drift) and drift <= max_log_ratio and math.isfinite(world_kl) and world_kl <= .02 * 21
        if not accepted:
            actor.load_state_dict(before); optimizer.load_state_dict(opt_before)
        changed = sum(not torch.equal(before[k], v) for k, v in actor.state_dict().items())
        reports.append(dict(epoch=epoch, accepted=accepted, loss=total, changed_parameter_tensors=changed,
                            world_kl_estimate=world_kl, gradient_norm=float(norm), max_log_ratio=drift,
                            behavior_replay_absmax=max_behavior_error, pooled_cohorts=len(batches),
                            advantage_scales=[b.advantage_scale for b in batches]))
        if not accepted:
            break
    return reports
