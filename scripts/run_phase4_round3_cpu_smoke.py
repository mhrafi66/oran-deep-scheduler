#!/usr/bin/env python3
"""Short deterministic Phase IV reward/clock integration smoke (no Sionna)."""
from __future__ import annotations
import torch
from oran_scheduler.schedulers.allocation import CellAllocation
from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.phase4_training_world import Phase4CohortConfig, Phase4TrainingWorld
from oran_scheduler.simulator.phase4_observation import PublishedRadioTensors
from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
from oran_scheduler.simulator.service_aware_nr_grants import (
    NRGrantAssembler, NRBandwidthPart, PDSCHDataRegion, WholeGrantLink,
)
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival


def report(public):
    ue = torch.zeros(40, 4)
    valid = torch.zeros(40, dtype=torch.bool)
    valid[0] = True
    edge = torch.zeros(40,18,8)
    edge_valid = torch.zeros(40,18,dtype=torch.bool)
    edge_valid[0,:] = True
    edge[0,:,5] = 1
    edge[0,:,7] = 1
    rbg = torch.zeros(18,6)
    rbg[:,2] = 1
    return PublishedRadioTensors(
        0, ue, valid, edge, edge_valid,
        torch.zeros(18,40,40,4), rbg,
        'published:deterministic-cpu-fixture',
    )


def links(public, decision, retries):
    assigned = tuple(int(x) for x in torch.nonzero(
        (decision.allocation.candidate_by_user_slot == 0).any(dim=0)
    ).flatten().tolist())
    return {0: WholeGrantLink(0, assigned, 0, 0.)} if assigned else {}


def main():
    packet = Phase4PacketWorld(
        num_ues=40, flows=[QoSFlowSpec(0,'urgent',1,10,pdb_ttis=2)],
        feedback_delay_ttis=2, seed=3,
    )
    grants = NRGrantAssembler(
        bandwidth=NRBandwidthPart(18,1), region=PDSCHDataRegion(),
        channel_num_prbs=18, tbs_backend=lambda specs: [1024]*len(specs),
    )
    cfg = Phase4CohortConfig(injection_ttis=1,max_deadline_ttis=2,max_ack_delay_ttis=2)
    env = Phase4TrainingWorld(
        packet_world=packet,grants=grants,class_by_flow={(0,'urgent'):0},
        link_provider=links,radio_provider=report,config=cfg,
        admitted_ues=(0,),
    )
    state = env.reset(initial_arrivals=[FlowPacketArrival(0,'urgent',100)])
    state.require_training_ready()
    accumulated = torch.zeros(44, dtype=torch.float64)
    time_trace = []
    while env.closed is None:
        t = env.state.tti_index
        slots = torch.full((1,18), -1, dtype=torch.long)
        if t == 0:
            slots[0,0] = 0
        tr = env.step(decision=DownlinkSchedulingDecision(CellAllocation(slots),(0,),None),
                      prefix_count=8)
        time_trace.append((tr.tti_index, tr.reward, tr.scheduled.scheduled_tb_count))
        accumulated += torch.tensor(tr.reward_and_costs, dtype=torch.float64)
    final = env.closed
    assert final.offered_bytes == final.timely_bytes == 100 and final.failed_bytes == 0
    assert final.reward == .0008
    assert len(final.costs) == 43
    assert torch.allclose(accumulated, torch.tensor((final.reward,*final.costs),dtype=torch.float64),atol=1e-12,rtol=0)
    assert time_trace[0] == (0,0.,1)
    assert time_trace[2][0] == 2 and time_trace[2][1] == .0008
    assert len(time_trace) == cfg.total_ttis
    print('ROUND3_ORIGINAL_BYTES_AND_43_COSTS_PASS')
    print('ROUND3_PUBLIC_ACK_TIME_AND_DRAIN_PASS')
    print('ROUND3_CPU_SMOKE_PASS')
    print('TIMELINE:',time_trace)
    print('COHORT:',{'offered':final.offered_bytes,'timely':final.timely_bytes,
                      'failed':final.failed_bytes,'reward':final.reward})

if __name__ == '__main__':
    main()
