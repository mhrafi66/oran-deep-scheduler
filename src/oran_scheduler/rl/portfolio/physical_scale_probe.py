"""Fail-closed, bounded dimension probes for Phase IV shared real PHY.

These are NOT training configurations, throughput evaluations or 4,624-TTI
certificates. Their purpose is to discover the first combined physical scale
that is infeasible before submitting any six-model full-scale campaign.
"""
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol


STAGES = {
    # one UE per cell: establish simultaneous inter-cell physical coupling
    '21cell-radio': (21, 1, 18),
    # forty UE identities in every cell, on reduced training bandwidth
    '21cell-pool': (21, 40, 18),
    # combined cell / user / evaluation-frequency geometry (expensive)
    '21cell-fullband': (21, 40, 273),
}


def stage_protocol(stage: str) -> TemporalProtocol:
    if stage not in STAGES:
        raise ValueError('Unknown physical-scale probe stage')
    cells, users, prbs = STAGES[stage]
    # Three physical TTIs total. No full campaign or arbitrary CLI horizons.
    return TemporalProtocol(active_cells=cells, users=users, prbs=prbs,
                            injection=1, deadline=1, ack_delay=1,
                            report_age=0, report_period=1,
                            packet_bytes=64, arrival_probability=0.0,
                            missing=.05, nmse_db=-20., speed_kmh=30.)


def stage_contract(stage: str) -> dict:
    p=stage_protocol(stage)
    return {'stage': stage, 'cells': p.active_cells, 'ues_per_cell': p.users,
            'prbs': p.prbs, 'rbgs': 18, 'physical_ttis': p.total,
            'admitted_ue_identities': 21*p.users,
            'offered_packet_bytes': p.active_cells*p.users*p.packet_bytes,
            'qualification': 'short-horizon real-PHY feasibility only'}
