"""CPU ledger stress. Predetermined TBs isolate accounting from the physical modem."""
import json
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.phase4_objective import Phase4ObjectiveLedger
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival,QoSFlowSpec
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB


def main():
    summary=dict(cells=21,admitted_per_cell=40,injection=4096,deadline=512,ack_tail=16,
                 offered=0,timely=0,failed=0,originals=0,closed_cells=0)
    for c in range(21):
        users=range(40)
        flows=[QoSFlowSpec(u,'f',1,1,pdb_ttis=512) for u in users]
        w=Phase4PacketWorld(num_ues=40,origin_cell_id=c,flows=flows,seed=901+c,feedback_delay_ttis=16)
        ledger=Phase4ObjectiveLedger(num_ues=40,class_by_flow={(u,'f'):u%3 for u in users})
        for t in range(4625):
            arrivals=[FlowPacketArrival(u,'f',100) for u in users] if t in (0,2048,4095) else ()
            pub=w.begin_tti(tti_index=t,arrivals=arrivals)
            ledger.accept(tti_index=t,events=pub.new_public_events,offer_lookup=w.event_offers(pub.new_public_events))
            if t==4624:break
            # Exercise on-deadline decode, delayed feedback and omitted-user failures.
            service=range(0,40,2) if t in (511,2559,4606) else ()
            w.execute_tti(transport_blocks=[DownlinkTB(u,100,0.) for u in service],
                          planned_flow_bytes={(u,'f'):100 for u in service})
        totals=w.totals()
        closed=ledger.close(rows=w.records())
        assert totals['pending_harq']==totals['unresolved_original_bytes']==0
        assert closed.offered_by_ue==(300,)*40
        assert closed.timely_by_ue==tuple(0 if u%2 else 300 for u in users)
        assert len(closed.costs)==43 and all(closed.costs[u]>0 for u in range(1,40,2))
        assert all(r.timely_completion_ack_tti==r.offer.deadline_tti+16 for r in w.records() if r.offer.ue_index%2==0)
        summary['offered']+=closed.offered_bytes
        summary['timely']+=closed.timely_bytes
        summary['failed']+=closed.failed_bytes
        summary['originals']+=closed.original_packet_count
        summary['closed_cells']+=1
    print(json.dumps(summary,sort_keys=True))


if __name__=='__main__':main()
