"""CPU-only contract tests: no claim of real-Sionna integration."""
from pathlib import Path
import json
import pytest
import torch
from run_phase6_r_competitive_training import (
    scenario_parameters, cohort_flow, check_provenance, published_silent_radio,
)


def test_fresh_seeds_and_packet_demand_cycle():
    got = [scenario_parameters(i, 2000) for i in range(6)]
    assert got == [(2000,64), (3009,128), (4018,256),
                   (5027,64), (6036,128), (7045,256)]
    with pytest.raises(ValueError):
        scenario_parameters(-1,2)


def test_two_ue_per_cell_offers_are_isolated():
    rows = cohort_flow(3,128)
    assert set(rows) == {0,1,2}
    for packets in rows.values():
        assert len(packets) == 2
        assert sorted(p.ue_index for p in packets) == [0,1]
    with pytest.raises(ValueError):
        cohort_flow(4,128)


def test_silent_cells_publish_invalid_but_causal_report():
    r = published_silent_radio(0)
    r.validate(1,num_ues=40,num_rbgs=18)
    assert not r.report_valid.any()
    assert not r.edge_valid.any()
    assert r.source_id.startswith('published:')


def test_provenance_rejects_changes(tmp_path: Path):
    parent=tmp_path/'original.pt'
    parent.write_bytes(b'static-training-parent-checksum')
    root=tmp_path/'training'
    a=check_provenance(root,active_cells=3,seed=2000,parent=parent)
    assert a==check_provenance(root,active_cells=3,seed=2000,parent=parent)
    assert json.loads((root/'competitive_training_provenance.json').read_text())==a
    with pytest.raises(ValueError,match='provenance'):
        check_provenance(root,active_cells=2,seed=2000,parent=parent)
