"""Small deterministic, CPU-only Phase IV Round 1 packet/HARQ smoke."""
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB


def run(tbler):
    w = Phase4PacketWorld(num_ues=1, origin_cell_id=0, seed=1,
        flows=[QoSFlowSpec(0, 'critical', 1, 10, pdb_ttis=1)],
        feedback_delay_ttis=2)
    before = w.begin_tti(tti_index=0, arrivals=(FlowPacketArrival(0, 'critical', 100),))
    w.execute_tti(transport_blocks=[DownlinkTB(0, 100, tbler)],
                  planned_flow_bytes={(0, 'critical'): 100})
    pending = w.begin_tti(tti_index=1)
    w.execute_tti(transport_blocks=[], planned_flow_bytes={})
    after = w.begin_tti(tti_index=2)
    w.execute_tti(transport_blocks=[], planned_flow_bytes={})
    return before, pending, after, w.totals()


if __name__ == '__main__':
    _, success_pending, success_ack, success_totals = run(0.)
    _, failure_pending, failure_nack, failure_totals = run(1.)
    assert success_pending == failure_pending
    assert success_totals['timely_original_bytes'] == 100
    assert failure_totals['timely_original_bytes'] == 0
    assert success_pending.total_backlog_bytes == 100
    assert success_ack.total_backlog_bytes == 0
    assert failure_nack.total_backlog_bytes == 0  # deadline already passed
    assert failure_totals['failed_original_bytes'] == 100
    print('PASS Round-1: private success/failure has identical pre-ACK public state')
    print('PASS Round-1: late ACK confirms on-time decode exactly once')
    print('PASS Round-1: failed decode counts full original packet after expiry')
    print('SUCCESS totals:', success_totals)
    print('FAILURE totals:', failure_totals)
