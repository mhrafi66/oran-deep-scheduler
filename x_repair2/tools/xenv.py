"""Shared helpers for X experiments (scratch; run against a given source checkout)."""
import os, sys, json, time
from pathlib import Path

def setup(root):
    root = Path(root).resolve()
    for p in (root / 'scripts', root / 'src', root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.environ.setdefault('PYTHONHASHSEED', '0')
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    torch.use_deterministic_algorithms(True)
    return root

def config(root, name='temporal/X.json'):
    from oran_scheduler.rl.portfolio.campaign_contract import validate_config
    return validate_config(json.loads((Path(root) / 'configs' / name).read_text()))

def fresh_learner(cfg, device='cpu'):
    import torch
    from run_phase4_portfolio_world_smoke import ACTORS
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.utils.physical_rng import bootstrap
    bootstrap(cfg['seed'], 'X')
    actor = ACTORS['X']().to(device)
    learner = IndependentLearner('X', actor, cfg)
    return learner

def protocol(cfg):
    from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
    return TemporalProtocol(**cfg['temporal'])
