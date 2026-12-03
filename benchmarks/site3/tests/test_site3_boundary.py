"""Stage 3f boundary / regression tests.

Artifact tests (always run): the recorded run proves (a) scheduling invariance to remote report rows, (b) X-C learning
invariance to remote feedback, (c) mode-A decisions reproduce the recorded behaviour, (d) the exact shared-report
variant is decision-identical, (e) an actual learner update completed while scheduling in mode C.
Live tests (run when SITE3_FIXTURE points at a capture fixture; ~1 min each on the RTX 6000 Ada): re-run learn_site.py
clean and --perturb-remote and require identical actor sha256.
"""
import json, os, subprocess, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get('SITE3_RUN', ROOT / 'site_bench/runs/run_20261125T1055'))
PY = os.environ.get('SITE3_PY', str(Path.home() / 'miniconda3/envs/oran_scheduler/bin/python'))
load = lambda n: json.load(open(RUN / n))


def test_scheduling_invariant_to_remote_reports():
    s = load('A_xc_perturb_remote.json')
    assert s['perturb_remote'] and s['summary']['decisions_match'] is True and s['summary']['decisions_checked'] == 96


def test_recorded_decisions_reproduced():
    for n in ('A_xc_sampled.json', 'A_xc_sampled_shared_report.json'):
        s = load(n)['summary']; assert s['decisions_match'] is True and s['decisions_checked'] == 96


def test_xc_learning_invariant_to_remote_feedback():
    c, p = load('B_xc_clean.json'), load('B_xc_perturb_remote.json')
    assert p['perturb_remote'] and not c['perturb_remote']
    assert [r['actor_sha256'] for r in c['rows']] == [r['actor_sha256'] for r in p['rows']]
    assert [r['accepted'] for r in c['rows']] == [r['accepted'] for r in p['rows']]
    assert c['rows'][1]['optimizer_steps'] > 0 and c['rows'][0]['actor_sha256'] != c['rows'][1]['actor_sha256']   # genuine update


def test_concurrent_update_actually_ran():
    s = json.load(open(RUN / 'C_xc_concurrent/concurrent.json'))['summary']
    assert s['learner_updates_completed_while_scheduling'] >= 1 and len(s['weight_loads']) >= 1


@pytest.mark.skipif(not os.environ.get('SITE3_FIXTURE'), reason='set SITE3_FIXTURE to a capture_site.py fixture')
def test_live_learning_boundary(tmp_path):
    fx = os.environ['SITE3_FIXTURE']; sha = []
    for extra in ([], ['--perturb-remote']):
        out = tmp_path / ('p.json' if extra else 'c.json')
        subprocess.run([PY, str(ROOT / 'site_bench/learn_site.py'), '--fixture', fx, '--out', str(out)] + extra, check=True,
                       env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1'), capture_output=True)
        sha.append([r['actor_sha256'] for r in json.load(open(out))['rows']])
    assert sha[0] == sha[1]
