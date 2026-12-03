#!/usr/bin/env python3
"""First native X update under behavior resampling (E1b + E2), on CPU or CUDA. Resumable per replicate.

Same initial actor, critic, physical world (cohort 0 of the config) and duals in every replicate; only the policy
sampling seed differs (replicate 0 = native generator seed). For each replicate:
  * the first-epoch PPO gradient (ratio 1, entropy included) for advantage treatments: source (this checkout's critic),
    centered (source minus its batch mean), random_critic (orthogonal unscaled conditioned full-pool critic, fixed seed);
  * the native 2-epoch PPO update for each treatment and the fixed-panel greedy summary before/after
    (goal / residual STOP margins, UE-RBG assignments on the panel of the initial actor's greedy rollout on --panel-seed).
Summary (--summarize): cross-replicate gradient cosines, unbiased signal/noise power, sign-flip agreement p-value, and
the spread of the panel STOP-margin drift. Outputs JSON + per-replicate gradient .pt files under --out.

--cpu-sampling (CUDA only): draw every behavior sample from the CPU generator stream that a CPU run would use, so a
CUDA run differs from the CPU run only by floating-point numerics (device-matched control). --initial loads serialized
initial actor/critic weights (e.g. the CPU canonical ones) instead of initializing on the device."""
import argparse, copy, dataclasses, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', type=Path, default=HERE.parent); ap.add_argument('--config', default='temporal/X.json')
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--replicates', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--panel-seed', type=int, default=22490017)
    ap.add_argument('--initial', type=Path, help='torch file with {"actor": state, "critic": state}')
    ap.add_argument('--cpu-sampling', action='store_true'); ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    root = a.source.resolve()
    for p in (HERE, root / 'scripts', root / 'src', root):
        sys.path.insert(0, str(p))
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4'))); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        return summarize(a.out)
    from oran_scheduler.rl.portfolio.campaign_contract import validate_config, source_fingerprint
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.rl.portfolio.prefix_training import freeze_prefix_batch, prefix_ppo_epochs, replay_components
    from oran_scheduler.rl.portfolio.network_models import FullPoolNetworkValue, initialize_phase4
    from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
    from oran_scheduler.rl.portfolio.physical_trajectory import PortfolioPhysicalTrajectoryCollector
    from oran_scheduler.rl.portfolio.network_models import capture_public_frame
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    from oran_scheduler.utils.physical_rng import bootstrap
    from oran_scheduler.utils.repro_trace import digest
    from run_phase4_portfolio_world_smoke import ACTORS
    from x_panel import probe, summarize as panel_summary, build_panel
    cfg = validate_config(json.loads((root / 'configs' / a.config).read_text()))
    fp = source_fingerprint(root); dev = a.device; prices = torch.full((21, 43), .1, dtype=torch.float64)
    if a.cpu_sampling:
        install_cpu_sampling()

    def learner():
        bootstrap(cfg['seed'], 'X'); actor = ACTORS['X']().to(dev); L = IndependentLearner('X', actor, cfg)
        if a.initial:
            w = torch.load(a.initial, map_location=dev, weights_only=True)
            L.actor.load_state_dict(w['actor']); L.critic.load_state_dict(w['critic'])
        return L

    L0 = learner(); init_sha = digest(L0.actor.state_dict())
    panel_file = a.out / 'panel.pt'
    if not panel_file.exists():
        panel, keys, row = build_panel(root, L0.actor, seed=a.panel_seed, device=dev, config=a.config)
        torch.save(dict(panel=panel, keys=keys, row=row, initial_actor_sha256=init_sha), panel_file)
    P = torch.load(panel_file, weights_only=False)
    if P['initial_actor_sha256'] != init_sha:
        raise SystemExit('Panel was built from a different initial actor')
    panel = P['panel']
    meta = dict(source_sha256=fp, device=dev, cpu_sampling=a.cpu_sampling, initial_actor_sha256=init_sha,
                panel_seed=a.panel_seed, panel_row=P['row'], initial_panel=panel_summary(probe(L0.actor, panel)))
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=1, default=str))
    protocol = TemporalProtocol(**cfg['temporal'])
    for k in [int(x) for x in a.replicates.split(',')]:
        out = a.out / f'rep{k}.json'
        if out.exists():
            continue
        t0 = time.time(); L = learner()
        ps = None if k == 0 else cfg['seed'] + 7919 * k
        with torch.no_grad():
            world = TemporalWorld(protocol, layout_seed=cfg['seed'], cohort_seed=cfg['seed'], prices=prices, version=0, device=dev)
            col = PortfolioPhysicalTrajectoryCollector('X'); frames = []
            for t in range(protocol.total):
                frames.append(capture_public_frame(world.net.states))
                tr, decisions, snaps = world.policy_step('X', L.actor.eval(), greedy=False, record=True, policy_seed=ps)
                col.append(tr, actors=snaps)
            closed = [world.net.cells[c].world.closed for c in range(21)]
            traj = col.freeze()
        base = freeze_prefix_batch(traj, tuple(frames), L.critic, prices, trace_lambda=cfg['gae_lambda'])
        mean = float(torch.tensor(list(base.advantages.values()), dtype=torch.float64).mean())
        centered = dataclasses.replace(base, advantages={key: v - mean for key, v in base.advantages.items()})
        torch.manual_seed(cfg['seed'] + 31); crit = FullPoolNetworkValue(conditioned=True); initialize_phase4(crit)
        rnd = freeze_prefix_batch(traj, tuple(frames), crit.to(dev), prices, trace_lambda=cfg['gae_lambda'])
        res = dict(rep=k, policy_seed=ps, timely_bytes=sum(x.timely_bytes for x in closed),
                   offered_bytes=sum(x.offered_bytes for x in closed), treatments={})
        from oran_scheduler.rl.portfolio.x_evidence_gate import surrogate_gradient
        grads = {}
        for name, batch in (('source', base), ('centered', centered), ('random_critic', rnd)):
            v = torch.tensor(list(batch.advantages.values()), dtype=torch.float64)
            grads[name] = surrogate_gradient(L.actor, batch, entropy_coefficient=.001).float()
            M = learner(); ref = copy.deepcopy(M.actor).eval().requires_grad_(False); after = []; reports = []
            for _ in range(cfg['epochs']):
                reports += prefix_ppo_epochs(M.actor, ref, M.optimizers['actor'], batch, epochs=1, entropy_coefficient=.001)
                after.append(panel_summary(probe(M.actor, panel)))
                if not reports[-1]['accepted']:
                    break
            res['treatments'][name] = dict(advantage=dict(mean=float(v.mean()), std=float(v.std(unbiased=False)),
                                                          frac_positive=float((v > 0).double().mean()), n=int(v.numel())),
                                           reports=reports, after=after)
        torch.save(grads, a.out / f'grad_rep{k}.pt')
        res['seconds'] = round(time.time() - t0, 1)
        out.write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(rep=k, timely=res['timely_bytes'], seconds=res['seconds'],
              dres={n: round(t['after'][-1]['residual'].get('mean_margin', 0) - meta['initial_panel']['residual'].get('mean_margin', 0), 5)
                    for n, t in res['treatments'].items()})), flush=True)


def install_cpu_sampling():
    """Device-matched control: CPU generator streams for every behavior sample, whatever the policy device."""
    import torch
    import oran_scheduler.rl.portfolio.temporal_collection as tc
    import oran_scheduler.rl.portfolio.x_actor as xa
    import oran_scheduler.rl.portfolio.x_bundles as xb
    from oran_scheduler.utils.physical_rng import policy_generator
    from oran_scheduler.rl.portfolio.common import masked_choice as base
    tc.policy_generator = lambda seed, arch, cell, t, device: policy_generator(seed, arch, cell, t, 'cpu')
    def choice(logits, legal, action=None, *, greedy=False, generator=None):
        if action is None and not greedy and generator is not None and generator.device.type == 'cpu' and logits.device.type != 'cpu':
            # Same float32 operations as common.masked_choice on CPU, applied to the device logits copied to CPU.
            z = logits.detach().cpu().masked_fill(~legal.cpu(), torch.finfo(logits.dtype).min)
            probs = torch.nn.functional.log_softmax(z, -1).exp()
            action = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1, generator=generator).reshape(probs.shape[:-1]).to(logits.device)
        return base(logits, legal, action, greedy=greedy, generator=generator)
    xa.masked_choice = xb.masked_choice = choice


def summarize(out):
    import itertools, statistics as st, torch
    sys.path.insert(0, str(HERE.parent / 'src'))
    from oran_scheduler.rl.portfolio.x_evidence_gate import sign_flip_agreement
    meta = json.loads((out / 'meta.json').read_text())
    reps = sorted((json.loads(p.read_text()) for p in out.glob('rep*.json')), key=lambda r: r['rep'])
    G = {r['rep']: torch.load(out / f"grad_rep{r['rep']}.pt") for r in reps}
    result = dict(meta=meta, replicates=len(reps), treatments={})
    for name in ('source', 'centered', 'random_critic'):
        d = [r['treatments'][name]['after'][-1]['residual'].get('mean_margin', 0) - meta['initial_panel']['residual'].get('mean_margin', 0) for r in reps]
        dg = [r['treatments'][name]['after'][-1]['goal'].get('mean_margin', 0) - meta['initial_panel']['goal'].get('mean_margin', 0) for r in reps]
        vs = [G[r['rep']][name].double() for r in reps]
        entry = dict(residual_margin_drift=d, goal_margin_drift=dg, residual_toward_stop=sum(x > 0 for x in d),
                     residual_drift_mean=st.mean(d), residual_drift_sd=st.stdev(d) if len(d) > 1 else None,
                     panel_assignments_after=[r['treatments'][name]['after'][-1]['assignments'] for r in reps])
        if len(vs) > 1:
            cs = [float(x @ y / (x.norm() * y.norm())) for x, y in itertools.combinations(vs, 2)]
            S = torch.stack(vs); n = len(vs)
            mu2 = (S.sum(0).norm() ** 2 - (S.norm(dim=1) ** 2).sum()) / (n * (n - 1))
            entry.update(cross_replicate_cosine_mean=st.mean(cs), cross_replicate_cosine_sd=st.stdev(cs) if len(cs) > 1 else None,
                         signal_to_noise_power=float(mu2 / ((S.norm(dim=1) ** 2).mean() - mu2)),
                         sign_flip=({k: v for k, v in sign_flip_agreement(vs).items() if k != 'gradient_norms'} if n <= 16 else None))
        result['treatments'][name] = entry
    (out / 'summary.json').write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({n: {k: v for k, v in e.items() if k in ('residual_drift_mean', 'residual_drift_sd', 'residual_toward_stop',
                                                              'cross_replicate_cosine_mean', 'signal_to_noise_power')}
                      for n, e in result['treatments'].items()}, indent=1))


if __name__ == '__main__':
    main()
