"""Regression tests for Astra temporal world identity and published CSI tagging.

GPU/Sionna integration is separately required; these tests are CPU-only.
"""
from dataclasses import replace

import pytest
import torch

from oran_scheduler.phy.csi import compute_ideal_svd_csi
from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_causal_phy import freeze_transmitter_from_report
from oran_scheduler.simulator.phase4_frequency_geometry import Phase4FrequencyGeometry
from oran_scheduler.simulator.service_aware_nr_grants import NRBandwidthPart


@pytest.mark.parametrize("prbs,rbg_size", [(18, 1), (273, 16)])
def test_temporal_report_geometry_survives_rank_override(prbs, rbg_size):
    geometry = Phase4FrequencyGeometry(NRBandwidthPart(prbs, rbg_size))
    # Two spatial modes, 18 native RBGs, one representative report-frequency.
    observed = torch.eye(2, dtype=torch.complex64).expand(1, 1, 18, 1, 1, 2, 2).clone()
    scores = torch.ones((1, 1, 18), dtype=torch.float32)
    original = compute_ideal_svd_csi(observed, scores, scores)
    assert original.rbg_subcarrier_spans is None  # Legacy compatibility
    published = replace(original, rbg_subcarrier_spans=geometry.sc_spans)
    candidate_rank_override = published.recommended_rank.clone()
    candidate_rank_override[:] = 1
    published = replace(published, recommended_rank=candidate_rank_override)
    assert published.rbg_subcarrier_spans == geometry.sc_spans
    if prbs == 273:
        assert geometry.sc_spans[-1] == (3264, 3276)
    # A valid empty allocation still checks published vs transmit bandwidth.
    allocation = CellAllocation(torch.full((8, 18), -1, dtype=torch.long))
    kwargs = dict(
        allocation=allocation, candidate_ues=torch.tensor([0], dtype=torch.long),
        reported_csi=published, report_tti=0, decision_tti=0,
        subcarriers_per_rbg=geometry.nominal_sc_per_rbg,
        serving_cell_index=0, tx_power_w=0.1, noise_power_w=1e-12,
        rbg_subcarrier_spans=geometry.sc_spans,
    )
    plan = freeze_transmitter_from_report(**kwargs)
    assert plan.rbg_subcarrier_spans == geometry.sc_spans
    # Do NOT remove the safety validation: a report from a different BWP is illegal.
    with pytest.raises(ValueError, match="frequency geometry"):
        freeze_transmitter_from_report(
            **{**kwargs, "reported_csi": replace(published, rbg_subcarrier_spans=None)}
        )


def test_silent_cell_flow_catalogue_matches_admitted_ue_identities():
    """Zero-traffic cells still expose configured zero-demand flow identities."""
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec
    from oran_scheduler.simulator.service_aware_nr_grants import NRGrantAssembler, PDSCHDataRegion

    users = tuple(range(12))
    flows = [QoSFlowSpec(u, 'service', (1, 2, 3)[u % 3], 10, pdb_ttis=3)
             for u in users]
    packet = Phase4PacketWorld(num_ues=40, flows=flows,
                               origin_cell_id=20, feedback_delay_ttis=1)
    grants = NRGrantAssembler(bandwidth=NRBandwidthPart(18, 1),
                              region=PDSCHDataRegion(), channel_num_prbs=18)
    world = Phase4TrainingWorld(
        packet_world=packet, grants=grants,
        class_by_flow={(u, 'service'): u % 3 for u in users},
        link_provider=lambda *_: {},
        admitted_ues=users, config=Phase4CohortConfig(1, 3, 1),
        require_radio_for_step=False,
    )
    state = world.reset(initial_arrivals=())
    assert tuple(f.ue_index for f in state.packets.flows) == users
    assert all(bool(state.tensors.ue_valid[u]) for u in users)
    assert not bool(state.tensors.eligible.any())
    assert world.objective.offered_by_ue == (0,) * 40
