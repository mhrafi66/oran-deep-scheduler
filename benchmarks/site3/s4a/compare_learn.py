#!/usr/bin/env python3
"""Original vs grouped X-C update: replay outputs, gradients, PPO reports, weights, optimizer state, RNG."""
import collections, json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
ra = collections.Counter((tuple(x[0]) if isinstance(x[0], list) else x[0], x[1], x[2]) for x in a['replays'])
rb = collections.Counter((tuple(x[0]) if isinstance(x[0], list) else x[0], x[1], x[2]) for x in b['replays'])
def rep(x):
    return [{k: e.get(k) for k in ('epoch', 'accepted', 'loss', 'gradient_norm', 'world_kl_estimate', 'max_log_ratio', 'behavior_replay_absmax', 'changed_parameter_tensors')}
            for r in x['reports'] if r for e in r]
out = dict(impl=(a['impl'], b['impl']),
           replay_calls=(len(a['replays']), len(b['replays'])),
           replay_outputs_identical_multiset=ra == rb,
           replay_grad_calls=(sum(1 for x in a['replays'] if x[2]), sum(1 for x in b['replays'] if x[2])),
           gradients_before_clip_identical=a['grads'] == b['grads'], gradient_digests=len(a['grads']),
           ppo_reports_identical=rep(a) == rep(b), reports=rep(a),
           weights_identical=a['weights'] == b['weights'], weights=a['weights'][:16],
           optimizer_state_identical=a['optimizer'] == b['optimizer'], optimizer_steps=(a['optimizer_steps'], b['optimizer_steps']),
           rng_cpu_identical=a['rng_cpu'] == b['rng_cpu'], rng_cuda_identical=a['rng_cuda'] == b['rng_cuda'])
print(json.dumps(out, indent=1, default=str))
