"""Stage 6: isolated three-cell compute benchmark artifacts: validators reject 3x40, checkpoints load, steps ran, 3 actor cells."""
import json
from pathlib import Path
import pytest
R = Path(__file__).resolve().parents[1] / 'site_bench/runs/s6'
L = lambda n: json.load(open(R / f'iso3_{n}.json'))


@pytest.mark.parametrize('arch', ['R', 'T', 'W'])
def test_rwt(arch):
    if not (R / f'iso3_{arch}.json').exists(): pytest.skip('not run')
    d = L(arch)
    assert d['runtime_validate'].startswith('REJECTED') and d['checkpoint_load'].startswith('loaded strictly')
    assert d['effective_cells']['actor_cells_recorded'] == [0, 1, 2] and d['effective_cells']['records'] == 48 and d['effective_cells']['frame_cells'] == 21
    assert d['actor_steps'] and d['actor_steps'][0]['accepted'] and d['critic_rows'] >= 1


@pytest.mark.parametrize('v', ['XA', 'XC'])
def test_x(v):
    if not (R / f'iso3_{v}.json').exists(): pytest.skip('not run')
    d = L(v); c = d['cohorts'][-1]
    assert d['validate_config'].startswith('REJECTED') and c['actor_cells'] == [0, 1, 2] and c['records'] == 48 and c['accepted'] == [True, True]


def test_s():
    if not (R / 'iso3_S.json').exists(): pytest.skip('not run')
    d = L('S')
    assert d['validate_d3_config'].startswith('REJECTED') and d['effective_cells']['actor_cells'] == [0, 1, 2]
    assert len(d['world_updates']['rows']) == 8 and d['branch']['physical_steps'] > 0
