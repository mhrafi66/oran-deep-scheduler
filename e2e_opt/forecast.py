#!/usr/bin/env python3
"""512-cohort forecast (ESTIMATE) from MEASURED per-stage costs, using the real Curriculum warm/taper/autonomous schedule.

Per-cohort cost model (seconds), measured on the same GPU:
  teacher episode  = collect[teacher] (PHY + graph teacher + traces) + imitate      (per episode, from the baseline)
  actor part       = collect[actor] + freeze[actor] + prefix PPO + fit[actor] + probes + checkpoint save
  cohort 0 only    = critic warm start (teacher_values: freeze[teacher] + fit[teacher]) per teacher episode
Optimised arms substitute replay-measured critic times (same captured workload) and, if enabled, PHY savings.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from oran_scheduler.rl.portfolio.rwt.curriculum import Curriculum

R = ROOT / 'e2e_opt/results'


def schedule(n=512):
    c = Curriculum(n, strong_fraction=.8, warm_fraction=.1, taper_fraction=.2)
    return [c.phase(i) for i in range(n)]


def stage(d, k):
    return d['stages'].get(k, {}).get('seconds', 0.)


def model(base, critic_factor=None, phy_factor=1.0, warm_teacher_critic_factor=None):
    """critic_factor: dict(freeze=x, fit=y) speedups for the actor update; phy factor applies to policy_step time."""
    r = base['rows'][0]
    ep = r['phase']['teacher_episodes']
    teacher_collect = stage(r, 'collect[teacher]') / ep
    phy_teacher = None
    imitate = stage(r, 'imitate') / ep
    actor_collect = stage(r, 'collect[actor]')
    freeze_a, fit_a = stage(r, 'freeze_prefix_batch[actor]'), stage(r, 'fit_prefix_values[actor]')
    ppo, probe = stage(r, 'prefix_ppo_epochs'), stage(r, 'preference_probe')
    warm = stage(r, 'freeze_prefix_batch[teacher]') + stage(r, 'fit_prefix_values[teacher]')
    save = r['checkpoint_save_seconds']
    phy_total = stage(r, 'world.policy_step(PHY+packets+actor)')
    phy_per_tti = phy_total / (r['teacher_ttis'] + r['main_ttis'])
    cf = critic_factor or dict(freeze=1., fit=1.)
    saved_phy_per_tti = phy_per_tti * (1 - 1 / phy_factor)
    teacher_ep = teacher_collect - 16 * saved_phy_per_tti + imitate
    actor = (actor_collect - 16 * saved_phy_per_tti) + freeze_a / cf['freeze'] + ppo + fit_a / cf['fit'] + probe + save
    warm_s = warm / (warm_teacher_critic_factor or 1.) / ep
    return dict(teacher_episode=teacher_ep, actor_part=actor, warm_per_episode=warm_s, phy_per_tti=phy_per_tti - saved_phy_per_tti)


def total(m, sched):
    s = 0.
    for i, ph in enumerate(sched):
        s += ph['teacher_episodes'] * m['teacher_episode'] + m['actor_part'] + (ph['teacher_episodes'] * m['warm_per_episode'] if i == 0 else 0)
    return s


if __name__ == '__main__':
    base = json.load(open(R / 'baseline_R/timing.json'))
    sched = schedule()
    print('phases:', {n: sum(p['name'] == n for p in sched) for n in ('warm', 'taper', 'autonomous')},
          'teacher episodes:', sum(p['teacher_episodes'] for p in sched))
    for name, kw in json.loads(sys.argv[1]).items() if len(sys.argv) > 1 else [('baseline', {})]:
        m = model(base, **kw)
        t = total(m, sched)
        warm_cohort = 4 * m['teacher_episode'] + m['actor_part']
        print(f"{name:28s} warm cohort {warm_cohort/60:6.1f} min | autonomous cohort {m['actor_part']/60:5.1f} min | 512 cohorts {t/3600:6.1f} h = {t/86400:4.1f} d")
