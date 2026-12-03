"""Stage 7S: three-cell S local update: 3 cells executed, clean 3-cell history, locality bitwise, native steps ran."""
import json
from pathlib import Path
import pytest
R = Path(__file__).resolve().parents[1] / 'site_bench/runs/s7s'
pytestmark = pytest.mark.skipif(not (R / 'S_local.json').exists(), reason='7S not run')
L = lambda n: json.load(open(R / f'{n}.json'))


def test_three_cells_executed_and_clean_history():
    a = L('S_local')
    assert a['shapes']['q_allocation'] == ['(3, 18, 40)'] and a['shapes']['q_cells'] == ['3'] and a['local_counters']['cells_per_row'] == [3]
    c = a['counts']; assert c['fresh_site_slots'] == 16 and c['historical_transitions'] == 16 and c['contrast_rows'] == 16
    assert a['fixture_log']['discarded_two_cell_history'] is True


def test_native_steps_ran():
    a = L('S_local')
    assert a['retrace']['regression_steps'] == 128 and a['world_mpo']['updates'] == 8 and sum(a['world_mpo']['accepted']) >= 2


def test_locality_bitwise():
    a, b = L('S_local'), L('S_local_scrambled')
    assert b['scramble'] and all(a[k] == b[k] for k in ('actor_sha256', 'q_sha256', 'prefix_sha256'))
