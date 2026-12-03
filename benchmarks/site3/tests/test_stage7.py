"""Stage 7: site-local learners: 3 cells per critic row, steps ran, locality (scramble) bitwise, local faster than padded."""
import json
from pathlib import Path
import pytest
R = Path(__file__).resolve().parents[1] / 'site_bench/runs/s7'
L = lambda n: json.load(open(R / f'{n}.json'))
CASES = [('R', 'iso3'), ('R', 'w21'), ('T', 'iso3'), ('XA', 'iso3'), ('W', 'iso3')]


@pytest.mark.parametrize('arch,fx', CASES)
def test_locality_and_cells(arch, fx):
    a, b = L(f'{arch}_local_{fx}'), L(f'{arch}_local_{fx}_scrambled')
    assert a['local_counters']['cells_per_row'] == [3] and a['records'] == 48
    assert a['actor_sha256'] == b['actor_sha256'] and a['critic_sha256'] == b['critic_sha256']
    assert a['actor_steps'] and a['actor_steps'][0]['accepted'] and a['critic_rows'] >= 1


@pytest.mark.parametrize('arch', ['R', 'T', 'XA', 'W'])
def test_local_faster_and_isolation(arch):
    loc, pad, iso = L(f'{arch}_local_iso3'), L(f'{arch}_padded_iso3'), L(f'{arch}_isolate_iso3')['isolation']
    assert loc['update_s'] < pad['update_s']
    assert iso['compact_forward']['fit_s'] < iso['padded_forward']['fit_s'] / 4
    assert iso['padded_forward']['encoder_calls'] == 7 * iso['compact_forward']['encoder_calls']      # 21 vs 3 cells
