"""Shared harness for the R/W/T PF-teacher acceleration study (no training, no source edits at import).

* builds a TemporalWorld exactly as rwt/collection.collect does for a teacher episode
  (layout seed, cohort seed, channel_seed = event_seed(seed,'rwt-fading'), prices 0.1);
* drives it teacher-forced, as collect(teacher='MU-PF') does: labels = teacher_actions(world, arch, mu=True),
  then world.policy_step(arch, actor, greedy=False, forced_actions=labels) with the architecture's real checkpointed actor;
* traces every MU score call (band, selected candidates, total rate bits, per-UE rate bits) and every SDS result by
  wrapping run_pf_greedy_sds IN MEMORY in the module that calls it.
"""
from __future__ import annotations
import hashlib, sys
from pathlib import Path

sys.dont_write_bytecode = True
HOME = Path.home()
WORK = HOME / 'ORAN_RWT_Teacher_Optimization'
FROZEN = HOME / 'ORAN_RWT_15Cell_LongRun_20261119'
OUT = WORK / 'teacher_opt' / 'results'
CK = HOME / 'oran-rwt-long-15cells-20261119T211737Z'
CHECKPOINTS = dict(R=CK / 'r/segment-0/cohort_001.pt', W=CK / 'w/segment-1/cohort_012.pt', T=CK / 't/segment-2/cohort_013.pt')
TRAIN = dict(active_cells=15, users=40, prbs=18, injection=6, deadline=8, ack_delay=2, report_age=2, report_period=2,
             missing=.05, nmse_db=-20., speed_kmh=30., packet_bytes=128, arrival_probability=.35)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def protocol(**over):
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    return TemporalProtocol(**{**TRAIN, **over})


def make_world(p, seed, device='cuda:0'):
    import torch
    from oran_scheduler.rl.portfolio.temporal_collection import TemporalWorld
    from oran_scheduler.utils.event_rng import event_seed
    return TemporalWorld(p, layout_seed=seed, cohort_seed=seed, prices=torch.full((21, 43), .1, dtype=torch.float64),
                         version=0, device=device, channel_seed=event_seed(seed, 'rwt-fading') % (2**31 - 1))


def load_actor(arch, device='cuda:0'):
    import torch
    from oran_scheduler.rl.portfolio.rwt.runtime import make_actor
    from oran_scheduler.rl.portfolio.checkpoint_v2 import unpack
    p = torch.load(CHECKPOINTS[arch], map_location='cpu', weights_only=True)
    p = unpack(p) if 'learner' not in p else p
    a = make_actor(arch, device)
    a.load_state_dict(p['learner']['modules']['actor'], strict=True)
    return a.eval()


class Tracer:
    """Wraps run_pf_greedy_sds in a teacher module; records every score call and SDS result."""

    def __init__(self, module):
        self.module, self.orig = module, module.run_pf_greedy_sds
        self.calls, self.sds = [], []

    def __enter__(self):
        import torch
        orig = self.orig

        def bits(t):
            t = t.detach().reshape(-1).cpu().contiguous()
            return tuple(t.view(torch.int32).tolist()) if t.dtype == torch.float32 else tuple(t.view(torch.int64).tolist())

        def run(initial, n, avg, score, cfg, candidate_valid_mask=None):
            def traced(selected, band):
                s = score(selected, band)
                sl = selected.tolist() if hasattr(selected, 'tolist') else list(selected)
                self.calls.append((int(band), tuple(int(x) for x in sl), bits(s.total_rate_bps),
                                   bits(s.selected_candidate_rate_bps)))
                return s
            traced.__self__ = getattr(score, '__self__', None)   # keep the predictor reachable (flags, staging)
            res = orig(initial, n, avg, traced, cfg, candidate_valid_mask=candidate_valid_mask)
            self.sds.append((res.allocation.candidate_by_user_slot.detach().cpu().clone(), bits(res.rbg_rate_bps),
                             bits(res.rbg_pf_sum), int(res.num_phy_evaluations)))
            return res
        self.module.run_pf_greedy_sds = run
        return self

    def __exit__(self, *a):
        self.module.run_pf_greedy_sds = self.orig


def labels_record(labels):
    """Teacher output dict {cell: tensor | {'subset','allocation_actions'}} -> comparable CPU structure."""
    out = {}
    for c, v in sorted(labels.items()):
        if isinstance(v, dict):
            out[c] = {k: (None if x is None else (x.detach().cpu().clone(), str(x.dtype), str(x.device))) for k, x in v.items()}
        else:
            out[c] = (v.detach().cpu().clone(), str(v.dtype), str(v.device))
    return out


def same_labels(a, b):
    import torch
    if a.keys() != b.keys():
        return False
    for c in a:
        x, y = a[c], b[c]
        if isinstance(x, dict):
            if x.keys() != y.keys():
                return False
            for k in x:
                if (x[k] is None) != (y[k] is None):
                    return False
                if x[k] is not None and not (torch.equal(x[k][0], y[k][0]) and x[k][1:] == y[k][1:]):
                    return False
        elif not (torch.equal(x[0], y[0]) and x[1:] == y[1:]):
            return False
    return True
