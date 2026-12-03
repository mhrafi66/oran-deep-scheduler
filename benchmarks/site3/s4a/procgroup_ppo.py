"""Stage 4a, workstream B (exact variant): OPT-IN process-parallel replay for the SAME X-C PPO update.

Independent work: inside one PPO epoch the actor parameters are fixed, so the 48 recorded site decisions' teacher-forced
replays -- and each record's own gradient -- are independent. Persistent worker processes (own Python interpreter, own CUDA
context on the same GPU, same deterministic flags) each hold the actor and the cohort's snapshots and compute, for their
share of records concurrently:
  * no-grad replays (behaviour-likelihood check, post-epoch KL/drift check): (new component log-probs, entropies);
  * PPO records: the record's loss (formula copied verbatim from prefix_ppo_epochs) and the record's gradient
    g_i = d loss_i / d theta (actor.zero_grad(set_to_none) then loss.backward(): exactly the InputBuffer-summed gradient
    that AccumulateGrad receives for record i in the original single backward);
  * surrogate-gradient diagnostic records: torch.autograd.grad(loss_i, params) as in surrogate_gradient.
Within a record the X decision replay stays sequential (goal/bundle rounds, residual stages).
The main process keeps every order-sensitive step in the ORIGINAL record order: behaviour allclose check, trust-guard early
exit, entropy/loss finiteness checks, float accumulation of the loss, gradient accumulation p.grad = g_1; p.grad += g_2; ...
(the same in-place adds AccumulateGrad performs), clip_grad_norm_, optimizer.step, post-epoch drift/KL accumulation and
accept/rollback. Advantages, scale, clip, entropy coefficient, epochs and step boundaries are unchanged.
"""
from __future__ import annotations
import copy, math, os, sys, time
import torch
import torch.multiprocessing as mp

STATS = dict(worker_records=0, weight_loads=0, snapshot_sends=0, startup_s=None)


def _worker(conn, paths, dev):
    import copyreg, types
    copyreg.pickle(types.MappingProxyType, lambda m: (dict, (dict(m),)))
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.use_deterministic_algorithms(True)
    from run_phase4_portfolio_world_smoke import ACTORS
    from oran_scheduler.rl.portfolio.prefix_training import replay_components
    actor = ACTORS['X']().to(dev)
    snaps = {}
    conn.send('ready')
    while True:
        cmd = conn.recv()
        op = cmd[0]
        if op == 'stop':
            break
        if op == 'snaps':
            snaps = cmd[1]; conn.send('ok')
        elif op == 'weights':
            actor.load_state_dict(cmd[1]); actor.train(cmd[2]); conn.send('ok')
        elif op == 'nograd':
            out = []
            with torch.no_grad():
                for i in cmd[1]:
                    new, ent = replay_components(actor, snaps[i])
                    out.append((i, new.cpu(), ent.cpu()))
            conn.send(out)
        elif op == 'ppo':
            clip, ec, nframes, scale = cmd[2]
            out = []
            for i, adv in cmd[1]:
                snap = snaps[i]
                actor.zero_grad(set_to_none=True)
                new, entropy = replay_components(actor, snap)
                device = new.device
                old = snap.old_components.to(new)
                mask = snap.genuine.to(device)
                delta = new - old
                a = new.new_tensor([x / scale for x in adv])
                ratio = delta.exp()
                loss = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * mask).sum()
                loss = (loss - ec * (entropy * mask).sum()) / nframes
                ent_ok = bool(torch.isfinite(entropy).all()); loss_ok = bool(torch.isfinite(loss))
                req = bool(loss.requires_grad)
                grads = None
                if ent_ok and loss_ok and req:
                    loss.backward()
                    grads = [None if p.grad is None else p.grad.detach().cpu() for p in actor.parameters()]
                out.append((i, new.detach().cpu(), ent_ok, loss_ok, req, float(loss.detach()), grads))
            actor.zero_grad(set_to_none=True)
            conn.send(out)
        elif op == 'surrogate':
            clip, ec, nframes, scale = cmd[2]
            params = [p for p in actor.parameters() if p.requires_grad]
            out = []
            for i, adv in cmd[1]:
                snap = snaps[i]
                new, entropy = replay_components(actor, snap)
                device = new.device
                mask = snap.genuine.to(device)
                if not bool(mask.any()):
                    out.append((i, None)); continue
                old = snap.old_components.to(new)
                a = new.new_tensor([x / scale for x in adv])
                ratio = (new - old).exp()
                loss = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * mask).sum()
                loss = (loss - ec * (entropy * mask).sum()) / nframes
                if not loss.requires_grad:
                    out.append((i, None)); continue
                gs = torch.autograd.grad(loss, params, allow_unused=True)
                out.append((i, [None if g is None else g.detach().cpu() for g in gs]))
            conn.send(out)


class ReplayPool:
    def __init__(self, workers, paths, dev='cuda:0'):
        t = time.perf_counter()
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        # spawn would re-execute the parent's __main__ script in each worker; hide it so only this module is imported
        main = sys.modules['__main__']; saved = {k: getattr(main, k) for k in ('__file__', '__spec__') if hasattr(main, k)}
        for k in saved: delattr(main, k) if k == '__file__' else setattr(main, k, None)
        try:
            for _ in range(workers):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, list(paths), dev), daemon=True); p.start()
                self.conns.append(a); self.procs.append(p)
        finally:
            for k, v in saved.items(): setattr(main, k, v)
        for c in self.conns:
            assert c.recv() == 'ready'
        self.workers = workers; self._snaps_key = None
        STATS['startup_s'] = time.perf_counter() - t

    def _scatter(self, op, items, extra=None):
        parts = [items[k::self.workers] for k in range(self.workers)]
        for c, part in zip(self.conns, parts):
            c.send((op, part) if extra is None else (op, part, extra))
        res = {}
        for c in self.conns:
            for r in c.recv():
                res[r[0]] = r
        STATS['worker_records'] += len(items)
        return res

    def snaps(self, snaps):
        key = tuple(id(s) for s in snaps)
        if key != self._snaps_key:
            d = dict(enumerate(snaps))
            for c in self.conns: c.send(('snaps', d))
            for c in self.conns: c.recv()
            self._snaps_key = key; STATS['snapshot_sends'] += 1

    def weights(self, module):
        sd = {k: v.detach().cpu() for k, v in module.state_dict().items()}
        for c in self.conns: c.send(('weights', sd, module.training))
        for c in self.conns: c.recv()
        STATS['weight_loads'] += 1

    def close(self):
        for c in self.conns:
            try: c.send(('stop',))
            except Exception: pass


def _accumulate(params, grads, device):
    for p, g in zip(params, grads):
        if g is None:
            continue
        g = g.to(device)
        if p.grad is None:
            p.grad = g                     # AccumulateGrad: first contribution is taken as the gradient
        else:
            p.grad += g                    # AccumulateGrad: in-place add, record order


def make_prefix_ppo_epochs(pool):
    def prefix_ppo_epochs(actor, reference, optimizer, batch, *, epochs=4, clip=.1, entropy_coefficient=.001, max_log_ratio=.2, max_grad_norm=1.):
        if epochs not in range(1, 5) or not 0 < clip < 1 or entropy_coefficient < 0:
            raise ValueError('Invalid prefix PPO configuration')
        if any(p.requires_grad for p in reference.parameters()):
            raise ValueError('Frozen generating actor required')
        device = next(actor.parameters()).device
        entries = [(r.tti_index, c, s) for r in batch.trajectory.records for c, s in sorted(r.actors.items())]
        if any(s.architecture != 'X' for _, _, s in entries):
            raise ValueError('process-parallel replay implemented for X prefix PPO')
        snaps = [s for _, _, s in entries]
        pool.snaps(snaps)
        idx = list(range(len(entries)))
        max_behavior_error = 0.
        pool.weights(reference)
        olds = pool._scatter('nograd', idx)
        with torch.no_grad():
            for i, snap in enumerate(snaps):
                old = olds[i][1].to(device)
                max_behavior_error = max(max_behavior_error, float((old.cpu().double() - snap.old_components.double()).abs().max()))
                if not torch.allclose(old.cpu().double(), snap.old_components.double(), atol=2e-4, rtol=2e-5):
                    raise ValueError('Reference does not reproduce generating likelihood')
        reports = []
        params = list(actor.parameters())
        for epoch in range(epochs):
            before = copy.deepcopy(actor.state_dict()); opt_before = copy.deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            selector_pg = None
            pool.weights(actor)
            items = [(i, [batch.advantages.get((t, c, j), 0.) for j in range(len(s.old_components))]) for i, (t, c, s) in enumerate(entries)]
            res = pool._scatter('ppo', items, (clip, entropy_coefficient, len(batch.frames), batch.advantage_scale))
            for i, (t, c, snap) in enumerate(entries):
                _, new_cpu, ent_ok, loss_ok, req, loss_f, grads = res[i]
                new = new_cpu.to(device)
                old = snap.old_components.to(new)
                mask = snap.genuine.to(device)
                delta = new - old
                if not torch.isfinite(delta).all() or (bool(mask.any()) and float(delta[mask].abs().max()) > max_log_ratio):
                    optimizer.zero_grad(set_to_none=True)
                    return reports + [dict(epoch=epoch, accepted=False, reason='pre-update trust guard')]
                if not ent_ok or not loss_ok:
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError('Nonfinite prefix entropy/objective')
                if req:
                    _accumulate(params, grads, device)
                total += loss_f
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
                    pool.weights(actor)
                    outs = pool._scatter('nograd', idx)
                    for i, snap in enumerate(snaps):
                        new = outs[i][1].to(device); entropy = outs[i][2].to(device)
                        if not bool(torch.isfinite(new).all()) or not bool(torch.isfinite(entropy).all()):
                            raise FloatingPointError('Nonfinite updated native policy')
                        mask = snap.genuine.to(device)
                        if bool(mask.any()):
                            log_ratio = (new - snap.old_components.to(new))[mask]
                            world_kl += float((log_ratio.exp() - 1 - log_ratio).sum()) / len(batch.frames)
                            drift = max(drift, float((new - snap.old_components.to(new))[mask].abs().max()))
            except Exception:
                actor.load_state_dict(before); optimizer.load_state_dict(opt_before)
                raise
            accepted = math.isfinite(drift) and drift <= max_log_ratio and math.isfinite(world_kl) and world_kl <= .02 * 21
            if not accepted:
                actor.load_state_dict(before); optimizer.load_state_dict(opt_before)
            changed = sum(not torch.equal(before[k], v) for k, v in actor.state_dict().items())
            reports.append(dict(epoch=epoch, accepted=accepted, loss=total, changed_parameter_tensors=changed, world_kl_estimate=world_kl,
                                gradient_norm=float(norm), max_log_ratio=drift, behavior_replay_absmax=max_behavior_error,
                                selector_policy_grad_norm=(float(selector_pg.norm()) if selector_pg is not None else 0.),
                                selector_head_changed=any(k.startswith('selector.score.') and not torch.equal(v, before[k]) for k, v in actor.state_dict().items()),
                                advantage_scale=batch.advantage_scale))
            if not accepted: break
        return reports
    return prefix_ppo_epochs


def make_surrogate_gradient(pool):
    def surrogate_gradient(actor, batch, *, entropy_coefficient):
        params = [p for p in actor.parameters() if p.requires_grad]
        device = params[0].device
        grads = [torch.zeros_like(p, dtype=torch.float64) for p in params]
        entries = [(record.tti_index, c, snap) for record in batch.trajectory.records for c, snap in sorted(record.actors.items())]
        pool.snaps([s for _, _, s in entries]); pool.weights(actor)
        items = [(i, [batch.advantages.get((t, c, j), 0.) for j in range(len(s.old_components))]) for i, (t, c, s) in enumerate(entries)]
        res = pool._scatter('surrogate', items, (.1, entropy_coefficient, len(batch.frames), batch.advantage_scale))
        for i in range(len(entries)):
            gs = res[i][1]
            if gs is None:
                continue
            for acc, g in zip(grads, gs):
                if g is not None:
                    acc += g.to(device).double()
        return torch.cat([g.flatten() for g in grads]).cpu()
    return surrogate_gradient
