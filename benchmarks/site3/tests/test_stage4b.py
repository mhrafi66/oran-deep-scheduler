"""Stage 4b: paired closed-loop harness checks on the recorded smoke pair (site_bench/runs/s4b/accel/pair_analysis.json)."""
import json, os
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
P = Path(os.environ.get('SITE3_S4B', ROOT / 'site_bench/runs/s4b/accel/pair_analysis.json'))
pytestmark = pytest.mark.skipif(not P.exists(), reason='paired run not analysed yet')
R = json.load(open(P)) if P.exists() else {}


def test_identical_start():
    assert R['manifest']['same_initial']


def test_no_publication_control_before_activation():
    for w in ('pre_shift', 'post_shift_before_activation'):
        c = R['checks'][w]
        assert c['site_policy_identical'] and c['site_decisions_identical'] and c['service_identical'] and c['update_result_identical'], w


def test_exogenous_matching_survives_divergence():
    for w, c in R['checks'].items():
        assert c['exogenous_offered_identical_all_21_cells'], w


def test_activation_only_in_adapting_arm():
    acts = [e for e in R['events']['adapt'] if e['event'] == 'activate']
    upd = [e for e in R['events']['adapt'] if e['event'] == 'update_attempt' and e.get('accepted') and all(e['accepted'])]
    assert not [e for e in R['events']['frozen'] if e['event'] == 'activate']
    if upd:
        assert acts and acts[0]['slot'] == 32 and acts[0]['weights_sha'] == upd[0]['learner_weights_sha']


def test_deployment_cadence_does_not_activate_in_horizon():
    assert R['deployment_cadence']['activations'] == 0
