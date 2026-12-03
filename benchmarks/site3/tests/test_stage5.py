"""Stage 5: telemetry payload sufficiency (bitwise reproduction of validated X-C updates) and recorded sizes/timings."""
import json
from pathlib import Path
import pytest
R = Path(__file__).resolve().parents[1] / 'site_bench/runs/s5'
pytestmark = pytest.mark.skipif(not (R / 'payload/verify.jsonl').exists(), reason='stage 5 not run')


def test_payload_reproduces_validated_updates():
    rows = [json.loads(l) for l in open(R / 'payload/verify.jsonl') if l.startswith('{')]
    got = {r['config']: r for r in rows}
    assert got['window']['matches_validated'] and got['window']['actor_sha256'].startswith('e59a1cc5')
    assert got['block']['matches_validated'] and got['block']['actor_sha256'].startswith('37375b22')


def test_payload_sizes_recorded():
    s = json.load(open(R / 'payload/payload_sizes.json'))
    sizes = [c['payload_bytes'] for c in s['cohorts'].values()]
    assert len(sizes) == 4 and max(sizes) - min(sizes) < 4096 and s['batch64_payload_bytes'] > 3.9 * min(sizes)


def test_central_timings_genuine():
    for f in ('central_xc_21cells.json', 'central_xa_21cells_graph.json'):
        d = json.load(open(R / f)); row = d['rows'][-1]
        assert row['records'] == 336 and row['accepted'] == [True, True]
