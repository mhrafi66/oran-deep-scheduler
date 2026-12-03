"""Stage 4c: pilot-protocol development seed 70 (indices 70-77): pairing, matching, activation, frozen-control checks."""
import json, os
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'site_bench/runs/s4b/pilotproto_seed70'
pytestmark = pytest.mark.skipif(not (D / 'long_analysis.json').exists(), reason='seed-70 pair not analysed')
R = json.load(open(D / 'long_analysis.json')) if (D / 'long_analysis.json').exists() else {}
A = json.load(open(D / 'adapt/arm.json')) if (D / 'adapt/arm.json').exists() else {}
F = json.load(open(D / 'frozen/arm.json')) if (D / 'frozen/arm.json').exists() else {}


def test_complete_matched_horizon():
    assert len(A['cohorts']) == len(F['cohorts']) == 8 and R['cohorts_completed_matched'] == 8
    assert all(a['index'] == f['index'] and a['slot_range'] == f['slot_range'] for a, f in zip(A['cohorts'], F['cohorts']))


def test_pre_activation_identical():
    for w in ('pre_shift', 'post_shift_before_activation'):
        c = R['per_cohort'][w]
        assert c['differing_site_decisions'] == 0 and not c['ttis_with_different_site_ack_or_expiry'] and c['paired_diff']['timely_bytes'] == 0


def test_exogenous_csi_ledger_every_cohort():
    for w, c in R['per_cohort'].items():
        assert c['csi_report_digests_identical'] and c['exogenous_offered_identical'], w
        assert all(c['ledger_matches_closed_cohort'].values()) and not any(c['ledger_overflow_bytes'].values()) and not any(c['ledger_unresolved_bytes'].values()), w


def test_activations_and_frozen_serving():
    acts = [(e['slot'], e['version']) for e in A['events'] if e['event'] == 'activate']
    assert acts == [(32, 1), (48, 2), (64, 3), (80, 4), (96, 5), (112, 6)]
    assert not [e for e in F['events'] if e['event'] == 'activate']
    assert len({c['site_policy_sha'] for c in F['cohorts']}) == 1 and F['cohorts'][0]['site_policy_sha'] == A['initial_actor_sha']


def test_primary_recorded():
    p = R['primary_pooled_post_activation']
    assert p['adapt']['offered'] == p['frozen']['offered'] and p['diff_bytes'] == p['adapt']['timely'] - p['frozen']['timely']
