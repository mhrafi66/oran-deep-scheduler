"""Job-level exit status of the X GPU acceptance workflow (chpc_x/run_x_gpu_acceptance.sh and the Slurm wrapper).

A failed scientific acceptance must make the shell and the Slurm batch script exit nonzero (a Slurm COMPLETED 0:0 is not
a working scheduler). The run directory is synthetic: genuine checkpoint-format files, results and eval units bound to
this source's fingerprint, so only the acceptance step runs (STEPS=accept). No GPU and no Slurm are used: the batch
script is executed with bash and a stub conda."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import shutil
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from oran_scheduler.rl.portfolio.campaign_contract import source_fingerprint  # noqa: E402
from oran_scheduler.rl.portfolio.checkpoint_v2 import pack  # noqa: E402
from oran_scheduler.utils.repro_trace import digest  # noqa: E402

SEEDS = (22490017, 22491026, 22492035, 22493044, 23590019, 23591028, 24690017, 24691026)
REPS = (0, 1, 2)
ROOT = FP = None


@pytest.fixture(scope='module', autouse=True)
def source_copy(tmp_path_factory):
    """A self-consistent copy of this checkout (SOURCE_SHA256 = its own fingerprint): the orchestrator refuses a tree
    whose recorded fingerprint differs, which is the case in a development tree between freezes."""
    global ROOT, FP
    root = tmp_path_factory.mktemp('src') / 'oran-phase4-integrated'
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    for d in ('src', 'scripts', 'configs', 'tests', 'chpc_x'):
        shutil.copytree(REPO / d, root / d, ignore=ignore)
    for f in ('pyproject.toml', 'requirements-phase4-cpu.txt'):
        if (REPO / f).exists():
            shutil.copy2(REPO / f, root / f)
    FP = source_fingerprint(root)
    (root / 'SOURCE_SHA256').write_text(FP + '\n')
    ROOT = root
    yield


def _weights(v):
    return {'w': torch.full((3,), float(v)), 'b': torch.zeros(2)}


def build(run, *, cand_timely, accepted=2, drop=()):
    """cand_timely: {rep: timely packets per seed} ; drop: arms whose eval units are omitted."""
    initial = _weights(0.)
    sha = {}
    for kind in ('cand', 'ref'):
        for b in REPS:
            d = run / 'train' / f'{kind}_b{b}'; d.mkdir(parents=True)
            actor = _weights(1. + b) if (kind == 'ref' or accepted) else initial
            torch.save(pack(dict(learner=dict(x_initial=initial, modules=dict(actor=actor)), next_cohort=18)), d / 'checkpoint.pt')
            reports = [dict(cohort=i, update=dict(actor=[dict(accepted=i < accepted)])) for i in range(18)]
            (d / 'results.json').write_text(json.dumps(dict(reports=reports)))
            sha[(kind, b)] = (hashlib.sha256((d / 'checkpoint.pt').read_bytes()).hexdigest(), digest(actor))
    (run / 'resume').mkdir()
    (run / 'resume' / 'resume_check.json').write_text(json.dumps(dict(exact=True, accepted_actor_updates=accepted,
        accepted_after_resume_point=1 if accepted else 0, cohorts=12, interrupt_after=8, config='x')))

    def unit(arm, seed, mode, timely, assignments, ck, w):
        o = 128 * 70
        p = run / 'eval' / arm / f'{seed}-{mode}.json'; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(seed=seed, mode=mode, source_sha256=FP, checkpoint_sha256=ck, weights_sha256=w,
            weights='PF' if arm == 'PF' else 'trained', device='cpu',
            metrics=dict(offered_bytes=o, timely_bytes=128 * timely, failed_bytes=o - 128 * timely, physical_ttis=16,
                         scheduled_user_rbg_assignments=assignments, offered_packets=70, timely_packets=timely))))
    for s in SEEDS:
        unit('PF', s, 'PF', 8, 300, None, None)
        for m in ('greedy', 'sampled'):
            unit('initial', s, m, 20, 900, sha[('cand', 0)][0], digest(initial))
            for b in REPS:
                t = cand_timely[b]
                if f'candidate_b{b}' not in drop:
                    unit(f'candidate_b{b}', s, m, t if m == 'greedy' else 20, 0 if (t == 0 and m == 'greedy') else 900, *sha[('cand', b)])
                if f'reference_b{b}' not in drop:
                    unit(f'reference_b{b}', s, m, 18 if m == 'greedy' else 20, 900, *sha[('ref', b)])


def env(run, **extra):
    e = dict(os.environ, RUN=str(run), DEVICE='cpu', STEPS='accept', REPLICATES='0 1 2', PYTHON=sys.executable,
             CANDIDATE_CONFIG='temporal/X_gated_pilot.json', REFERENCE_CONFIG='temporal/X.json', ABLATIONS='')
    e.update(extra)
    return e


def orchestrate(run, **extra):
    return subprocess.run(['bash', str(ROOT / 'chpc_x' / 'run_x_gpu_acceptance.sh')], env=env(run, **extra),
                          capture_output=True, text=True, timeout=600)


def slurm(run, tmp, **extra):
    base = tmp / 'conda'; (base / 'etc' / 'profile.d').mkdir(parents=True)
    (base / 'etc' / 'profile.d' / 'conda.sh').write_text('conda() { :; }\n')
    return subprocess.run(['bash', str(ROOT / 'chpc_x' / 'x_gpu_acceptance.slurm')],
                          env=env(run, X_SOURCE=str(ROOT), X_CONDA_BASE=str(base), **extra), capture_output=True, text=True, timeout=600)


def acceptance(run):
    return json.loads((run / 'acceptance' / 'ACCEPTANCE.json').read_text())


def status(run):
    return json.loads((run / 'ENGINEERING_STATUS.json').read_text())


def test_unchanged_actor_c5_failure_gives_nonzero_shell_and_slurm_exit(tmp_path):
    run = tmp_path / 'run'; build(run, cand_timely={b: 20 for b in REPS}, accepted=0)
    p = orchestrate(run)
    assert p.returncode == 3, p.stdout[-2000:] + p.stderr[-2000:]
    assert acceptance(run)['verdict'] == 'FAIL: scientific criteria' and status(run)['engineering_complete'] is True
    assert 'SCIENTIFIC_ACCEPTANCE: FAIL (scientific criteria)' in p.stdout
    s = slurm(run, tmp_path)
    assert s.returncode == 3, s.stdout[-2000:] + s.stderr[-2000:]


def test_zero_service_replicate_gives_nonzero_exit(tmp_path):
    run = tmp_path / 'run'; build(run, cand_timely={0: 30, 1: 0, 2: 30})
    p = orchestrate(run)
    assert p.returncode == 3, p.stdout[-2000:] + p.stderr[-2000:]
    acc = acceptance(run)
    assert acc['replicate_results']['b1']['zero_service_seeds'] == list(SEEDS) and acc['replicate_results']['b0']['verdict'] == 'PASS'
    assert slurm(run, tmp_path).returncode == 3


def test_missing_replicate_units_are_incomplete_evidence(tmp_path):
    run = tmp_path / 'run'; build(run, cand_timely={b: 30 for b in REPS}, drop=('candidate_b2',))
    p = orchestrate(run)
    assert p.returncode == 2 and acceptance(run)['verdict'] == 'FAIL: incomplete or mismatched evidence'


def test_learning_in_every_replicate_passes(tmp_path):
    run = tmp_path / 'run'; build(run, cand_timely={0: 26, 1: 28, 2: 30})
    p = orchestrate(run)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert acceptance(run)['verdict'] == 'PASS' and slurm(run, tmp_path).returncode == 0


def test_engineering_failure_is_exit_4_and_keeps_artifacts(tmp_path):
    run = tmp_path / 'run'; build(run, cand_timely={b: 30 for b in REPS})
    (run / 'eval' / 'candidate_b1' / f'{SEEDS[0]}-greedy.json').unlink()    # re-evaluation fails on the stub checkpoint
    p = orchestrate(run, STEPS='eval accept')
    assert p.returncode == 4, p.stdout[-2000:] + p.stderr[-2000:]
    st = status(run)
    assert st['engineering_complete'] is False and any(s['step'].startswith('eval_cand_b1') for s in st['failed_steps'])
    assert acceptance(run)['verdict'] == 'FAIL: incomplete or mismatched evidence'
    assert (run / 'train' / 'cand_b1' / 'checkpoint.pt').exists() and (run / 'acceptance.log').exists()
