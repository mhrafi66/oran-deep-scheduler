"""Stage 4a: correctness checks on the recorded artifacts (site_bench/runs/s4a) + a live unit check of freeze_fast.

A. Faster grant: site-only report + freeze_fast give bitwise-identical allocations and every consumer-visible grant field
   (busy, empty, HARQ-retry and missing-CSI cases) for X-C and R; the faster path is actually faster.
B. Exact grouped replay (prefetch of no-grad replays on parallel CUDA streams): identical replay outputs, gradients before
   clipping, PPO reports, weights, optimizer state and RNG vs the original update, on the 16-slot window and the 64-slot block.
   The rejected all-thread variant is recorded as nondeterministic (must not be used).
"""
import json, os, sys, subprocess
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get('SITE3_S4A', ROOT / 'site_bench/runs/s4a'))
L = lambda n: json.load(open(R / n))


def test_grant_fields_bitwise():
    g = L('A_grant_parity.json')
    for arch in ('X', 'R'):
        d = g[arch]
        assert d['allocation_digests_equal'] == d['cells'] == 96
        for case, v in d['plan_fields_bitwise'].items():
            n, m = map(int, v.split('/')); assert n == m and m > 0, (arch, case)


def test_grant_fields_bitwise_nosync():
    g = L('A_grant_parity_nosync.json')
    for arch in ('X', 'R'):
        d = g[arch]
        assert d['allocation_digests_equal'] == d['cells'] == 96
        for case, v in d['plan_fields_bitwise'].items():
            n, m = map(int, v.split('/')); assert n == m and m > 0, (arch, case)


def test_grant_faster():
    for arch in ('X', 'R'):
        b = L(f'A_{arch}_before.json')['summary']
        for t in ('after', 'nosync'):
            a = L(f'A_{arch}_{t}.json')['summary']
            assert a['slot_ms']['p50'] < b['slot_ms']['p50'] and a['slot_ms']['p99'] < b['slot_ms']['p99']


@pytest.mark.parametrize('orig,opt', [('P_w16_orig', 'P_w16_pf2'), ('P_w16_orig', 'P_w16_pf3'), ('P_b64_orig', 'P_b64_pf2'), ('P_b256_orig', 'P_b256_pf2')])
def test_exact_grouped_update(orig, opt):
    out = subprocess.run([sys.executable, str(ROOT / 'site_bench/s4a/compare_learn.py'), str(R / f'B_{orig}_digests.json'), str(R / f'B_{opt}_digests.json')],
                         capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    for k in ('replay_outputs_identical_multiset', 'gradients_before_clip_identical', 'ppo_reports_identical', 'weights_identical',
              'optimizer_state_identical', 'rng_cpu_identical', 'rng_cuda_identical'):
        assert d[k] is True, k
    assert d['replay_calls'][0] == d['replay_calls'][1] > 0


def test_all_thread_variant_is_nondeterministic():
    shas = {json.load(open(f))['actor_sha256'] for f in R.glob('B_E2_all*_1*.json')} | {json.load(open(f))['actor_sha256'] for f in R.glob('B_w16_g4_1*.json')}
    assert len(shas) >= 2           # rejected: results vary run to run


@pytest.mark.skipif(not os.environ.get('SITE3_FIXTURE'), reason='set SITE3_FIXTURE (needs freeze_calls.pt)')
def test_live_freeze_fast_parity():
    out = subprocess.run([sys.executable, str(ROOT / 'site_bench/s4a/freeze_parity.py'), os.environ['SITE3_FIXTURE']], capture_output=True, text=True, check=True,
                         env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'))
    d = json.loads(out.stdout[out.stdout.index('{'):])
    for k in ('fast_full_report', 'fast_site_report', 'ref_site_report', 'nosync_site_report'):
        assert d[k]['bitwise_equal'] == d['calls'] == 78
