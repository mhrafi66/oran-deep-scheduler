"""X cell-immediate credit assignment (rl/portfolio/x_credit.py) on real tiny-world cohorts.

Three cohorts of the canonical initial X actor are collected once on the tiny temporal world (4 UEs per cell). The
deterministic Sionna CIR of (receiver, TTI) is memoized inside this module only to shorten the test (outcomes are
identical; the PHY source is untouched)."""
import copy
import json
from pathlib import Path
import pytest
import torch

from oran_scheduler.rl.portfolio import x_credit as XC
from oran_scheduler.rl.portfolio.campaign_contract import validate_config, validate_x_credit
from oran_scheduler.simulator.phase4_objective import SCALE_BITS, TARGET_Q

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / 'configs' / 'temporal' / 'X_credit_tiny_test.json').read_text())


@pytest.fixture(scope='module')
def cohorts():
    from oran_scheduler.simulator import phase4_temporal_radio as R
    src, memo = R.TemporalRadio._cir, {}

    def cir(self, u, t, *, dense=False):
        if dense:
            return src(self, u, t, dense=True)
        key = (self.seed, u, t)
        if key not in memo:
            memo[key] = src(self, u, t)
        return memo[key]
    R.TemporalRadio._cir = cir
    try:
        from run_phase4_portfolio_world_smoke import ACTORS
        from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
        from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal
        from oran_scheduler.rl.portfolio.w_service_duals import WServiceDualController
        from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
        from oran_scheduler.utils.physical_rng import bootstrap
        torch.use_deterministic_algorithms(True)
        cfg = validate_config(copy.deepcopy(CFG))
        bootstrap(cfg['seed'], 'X')
        actor = ACTORS['X']()
        learner = IndependentLearner('X', actor, cfg)
        duals = WServiceDualController().snapshot()
        p = TemporalProtocol(**cfg['temporal'])
        out = []
        for k in range(3):
            row, traj = collect_temporal('X', actor.eval(), p, layout_seed=cfg['seed'], cohort_seed=cfg['seed'] + 1009 * k,
                                         prices=duals, device='cpu')
            out.append((row, traj))
        yield dict(cfg=cfg, learner=learner, actor=actor, duals=duals, data=out, protocol=p)
    finally:
        R.TemporalRadio._cir = src


def test_config_validation():
    ok = dict(estimator='cell_immediate', baseline='block_loo', block_cohorts=6)
    assert validate_x_credit(dict(ok)) == ok
    for bad in (dict(ok, estimator='ue_band'), dict(ok, baseline='critic'), dict(ok, block_cohorts=1), dict(estimator='cell_immediate')):
        with pytest.raises(ValueError):
            validate_x_credit(bad)
    base = json.loads((ROOT / 'configs' / 'temporal' / 'X_native.json').read_text())
    gate = dict(block_cohorts=6, alpha=.05, statistic='sign-flip-unit-direction-v1')
    with pytest.raises(ValueError):   # window baseline cannot be gated
        validate_config(dict(base, x_credit=dict(ok, baseline='window'), x_update_gate=gate))
    with pytest.raises(ValueError):   # block sizes must agree
        validate_config(dict(base, x_credit=ok, x_update_gate=dict(gate, block_cohorts=8)))
    for name in ('X_native', 'X_credit', 'X_credit_gated', 'X_credit_pooled', 'X_gated_pilot'):
        validate_config(json.loads((ROOT / 'configs' / 'temporal' / f'{name}.json').read_text()))


def test_per_ue_feedback_reconciles_with_cell_reward_costs_and_closure(cohorts):
    A = cohorts['protocol'].active_cells
    for row, traj in cohorts['data']:
        ue = traj.physical_ue_feedback
        assert ue is not None and ue.shape == (len(traj.records), 21, 2, 40)
        fb = traj.physical_feedback
        assert torch.allclose(8 * ue[:, :, 0].sum(-1) / SCALE_BITS, fb[:, :, 0], atol=1e-12)
        # per-UE cost = s (q offered_u - timely_u) => q offered_u = cost_u / s + timely_u >= 0 and a multiple of q*128
        q_offered = fb[:, :A, 1:41] * SCALE_BITS / 8 + ue[:, :A, 0]
        assert bool((q_offered > -1e-6).all())
        assert torch.allclose(q_offered / (TARGET_Q * 128), (q_offered / (TARGET_Q * 128)).round(), atol=1e-6)
        assert int(ue[:, :, 0].sum()) == row['timely_bytes'] and int(ue[:, :, 1].sum()) == row['failed_bytes']
        assert bool((ue[:, A:] == 0).all())                       # silent cells carry nothing


def test_action_part_reproduces_native_step_and_lag_shift(cohorts):
    duals = cohorts['duals']; A = cohorts['protocol'].active_cells
    for _, traj in cohorts['data']:
        D = XC.cell_action_rewards(traj, duals, active_cells=A)          # raises unless D + exogenous == native step
        ue = traj.physical_ue_feedback.double(); s = 8.0 / SCALE_BITS
        lam = duals.double()
        assert torch.allclose(D, s * ((1 + lam[None, :A, :40]) * ue[:, :A, 0]).sum(-1)
                              - s * sum(lam[None, :A, 40 + k] * ue[:, :A, 1, k::3].sum(-1) for k in range(3)), atol=1e-12)
        I = XC.immediate_credit(traj, duals, lag=1, active_cells=A)
        assert torch.allclose(I[:-1], D[1:]) and bool((I[-1] == 0).all())
        assert torch.equal(XC.immediate_credit(traj, duals, lag=0, active_cells=A), D)


def test_block_loo_advantages_are_shared_by_all_components_of_a_cell_tti(cohorts):
    duals = cohorts['duals']; A = cohorts['protocol'].active_cells
    trajs = [t for _, t in cohorts['data']]
    batches = XC.block_batches(trajs, duals, lag=0, active_cells=A)
    I = torch.stack([XC.immediate_credit(t, duals, lag=0, active_cells=A) for t in trajs])
    assert torch.allclose(batches[0].baseline, (I[1] + I[2]) / 2) and len({b.advantage_scale for b in batches}) == 1
    for k, b in enumerate(batches):
        assert len(b.frames) == len(trajs[k].records)
        for rec in trajs[k].records:
            for c, snap in rec.actors.items():
                vals = {b.advantages[(rec.tti_index, c, j)] for j, g in enumerate(snap.genuine.tolist()) if g}
                assert len(vals) <= 1
                if vals:
                    assert vals.pop() == pytest.approx(float(I[k, rec.tti_index, c] - b.baseline[rec.tti_index, c]))


def test_credit_batches_drive_the_unchanged_native_ppo_and_gate(cohorts):
    from oran_scheduler.rl.portfolio.prefix_training import prefix_ppo_epochs
    from oran_scheduler.rl.portfolio.x_evidence_gate import surrogate_gradient, pooled_prefix_ppo_epochs, sign_flip_agreement
    duals = cohorts['duals']; A = cohorts['protocol'].active_cells
    batches = XC.block_batches([t for _, t in cohorts['data']], duals, lag=0, active_cells=A)
    actor = copy.deepcopy(cohorts['actor']).train()
    reference = copy.deepcopy(actor).eval().requires_grad_(False)
    grads = [surrogate_gradient(actor, b, entropy_coefficient=0.) for b in batches]
    assert all(bool(torch.isfinite(g).all()) and float(g.norm()) > 0 for g in grads)
    assert 0 < sign_flip_agreement(grads)['p_value'] <= 1
    a1 = copy.deepcopy(actor); opt = torch.optim.Adam(a1.parameters(), lr=1e-4)
    reps = pooled_prefix_ppo_epochs(a1, reference, opt, batches, epochs=2)
    assert reps and reps[0]['accepted'] and reps[0]['max_log_ratio'] <= .2 and reps[0]['world_kl_estimate'] <= .42
    assert any(not torch.equal(v, actor.state_dict()[k]) for k, v in a1.state_dict().items())
    a2 = copy.deepcopy(actor); opt2 = torch.optim.Adam(a2.parameters(), lr=1e-4)
    assert prefix_ppo_epochs(a2, reference, opt2, batches[0], epochs=2)[0]['accepted']


def test_learner_window_and_block_modes_and_checkpoint_boundaries(cohorts):
    from run_phase4_portfolio_world_smoke import ACTORS
    from oran_scheduler.rl.portfolio.integrated_training import IndependentLearner
    from oran_scheduler.utils.physical_rng import bootstrap
    duals = cohorts['duals']
    base = {k: v for k, v in cohorts['cfg'].items() if k not in ('x_credit', 'x_update_gate')}
    win = validate_config(dict(base, x_credit=dict(estimator='cell_immediate', baseline='window', block_cohorts=3)))
    bootstrap(win['seed'], 'X'); lw = IndependentLearner('X', ACTORS['X'](), win)
    r0 = lw.update(cohorts['data'][0][1], (), duals)
    assert r0['actor'] == [] and r0['x_gate']['decision'].startswith('no baseline yet') and r0['critic'] == []
    r1 = lw.update(cohorts['data'][1][1], (), duals)
    assert r1['x_gate']['decision'] in ('per-cohort PPO update', 'PPO rejected by trust guard')
    st = lw.state_dict(); assert len(st['x_credit_window']['history']) == 2
    bootstrap(win['seed'], 'X'); lw2 = IndependentLearner('X', ACTORS['X'](), win); lw2.load_state_dict(st)
    assert all(torch.equal(a, b) for a, b in zip(lw.x_credit_window.history, lw2.x_credit_window.history))
    blk = validate_config(dict(base, x_credit=dict(estimator='cell_immediate', baseline='block_loo', block_cohorts=2)))
    bootstrap(blk['seed'], 'X'); lb = IndependentLearner('X', ACTORS['X'](), blk)
    r = lb.update(cohorts['data'][0][1], (), duals)
    assert r['x_gate']['decision'] == 'collecting block' and not lb.commit_boundary()
    with pytest.raises(ValueError):
        lb.state_dict()
    r = lb.update(cohorts['data'][1][1], (), duals)
    assert r['x_gate']['decision'] in ('pooled PPO update', 'pooled PPO rejected by trust guard') and lb.commit_boundary()
    assert 'p_value' in r['x_gate'] and r['x_gate']['cohorts'] == 2
