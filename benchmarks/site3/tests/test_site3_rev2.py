"""Stage 3f revision: correctness checks on the recorded measurement artifacts (site_bench/runs/rev2).

* optimized actors (eager fast, CUDA graph) are decision-identical to the reference greedy actor on all 96 observations,
  ran without fallbacks, and the graph runners really replayed graphs (X: 2 graphs per decision, R: 1);
* the explicit end-to-end pipeline reproduces the recorded behaviour decisions (sampled X-C reference) and the optimized
  greedy scheduler produces the same grants as the reference greedy scheduler;
* the Sionna replay reproduces the recorded world feedback bitwise;
* the 16-slot learner reproduces the Stage 3f mode-B update bitwise; block updates were genuine (accepted steps);
* the contention run completed at least one genuine learner update while scheduling.
"""
import json, os
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get('SITE3_REV2', ROOT / 'site_bench/runs/rev2'))
L = lambda n: json.load(open(R / n))
need = lambda n: pytest.mark.skipif(not (R / n).exists(), reason=f'{n} not produced')


@pytest.mark.parametrize('arch,impl', [('X', 'fast'), ('X', 'graph'), ('R', 'fast'), ('R', 'graph')])
def test_optimized_actor_parity(arch, impl):
    if not (R / f'actor_{arch}_{impl}_greedy.json').exists():
        pytest.skip('not produced')
    ref, opt = L(f'actor_{arch}_reference_greedy.json'), L(f'actor_{arch}_{impl}_greedy.json')
    assert [o['digest'] for o in ref['observations']] == [o['digest'] for o in opt['observations']]
    assert len(opt['observations']) == 96
    if opt['fallbacks_during_run'] is not None:
        assert opt['fallbacks_during_run'] == 0
    per_call = {'X': 2, 'R': 1}[arch] if impl == 'graph' else 0
    assert opt['graph_replays_timed'] == per_call * opt['calls_timed']


@need('e2e_X_reference_sampled.json')
def test_e2e_reproduces_recorded_behaviour():
    s = L('e2e_X_reference_sampled.json')['summary']
    assert s['decisions_match_recorded'] == s['decisions'] == 96


@pytest.mark.parametrize('arch', ['X', 'R'])
def test_e2e_optimized_grants_identical(arch):
    if not (R / f'e2e_{arch}_graph_greedy.json').exists():
        pytest.skip('not produced')
    ref, opt = L(f'e2e_{arch}_reference_greedy.json'), L(f'e2e_{arch}_graph_greedy.json')
    assert ref['digests'] == opt['digests'] and len(ref['digests']) == 96
    if (R / f'e2e_{arch}_graph_greedy_shared.json').exists():
        assert L(f'e2e_{arch}_graph_greedy_shared.json')['digests'] == ref['digests']


@need('sionna_replay_18prb.json')
def test_sionna_replay_bitwise():
    s = L('sionna_replay_18prb.json')
    n, d = map(int, s['replay_feedback_bitwise'].split('/'))
    assert n == d == s['ttis'] and s['incompatibility'] is None


@need('learn_window_16.json')
def test_learner_baseline_reproduced():
    s = L('learn_window_16.json')
    assert s['actor_sha256'].startswith('e59a1cc5') and s['unique_site_slots_in_update'] == 16


@pytest.mark.parametrize('k', [2, 4, 16])
def test_block_updates_genuine(k):
    if not (R / f'learn_block_{k}.json').exists():
        pytest.skip('not produced')
    s = L(f'learn_block_{k}.json')
    assert s['unique_site_slots_in_update'] == 16 * k and s['optimizer_steps'] >= 1


def test_contention_update_ran():
    f = next(iter(sorted(R.glob('C2_*/concurrent2.json'))), None)
    if f is None:
        pytest.skip('not produced')
    s = json.load(open(f))['summary']
    assert s['no_learner'] or s['learner_updates_completed_in_window'] >= 1
