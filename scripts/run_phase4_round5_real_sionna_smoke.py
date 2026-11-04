"""Round 5: genuine generated-Sionna 273-PRB, 21-BS physical integration.

The 21 local world instances are NOT learned schedulers. A tiny two-UE
microbatch and ONE generated physical channel snapshot are used deliberately;
subsequent silent drain TTIs reuse the snapshot because no fading, aging, or
multi-TTI PHY calibration is claimed by this small geometry/integration gate.
"""
from __future__ import annotations

import argparse
import time
import torch


def run(device: str) -> None:
    if device != 'cuda:0' or not torch.cuda.is_available():
        raise RuntimeError('Use one allocated CHPC GPU via cuda:0')
    from sionna.phy.utils import dbm_to_watt
    from sionna.phy.constants import BOLTZMANN_CONSTANT
    from oran_scheduler.simulator.topology import (
        TopologyConfig, generate_topology, subset_topology_ues,
    )
    from oran_scheduler.simulator.channel import ChannelConfig, FrequencyChannelRuntime
    from oran_scheduler.simulator.phase4_frequency_geometry import (
        Phase4FrequencyGeometry, build_ragged_ideal_svd_report,
    )
    from oran_scheduler.simulator.phase4_experiment_provenance import (
        Phase4SeedPlan, estimate_channel_bytes, assert_microbatch_fits,
    )
    from oran_scheduler.simulator.phase4_causal_phy import (
        freeze_transmitter_from_report, finalize_causal_whole_grant_links,
    )
    from oran_scheduler.simulator.phase4_coupled_phy import (
        SilentCell, decode_coupled_frozen_plans,
    )
    from oran_scheduler.simulator.phase4_joint_world import Phase4JointWorld, LocalCell
    from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
    from oran_scheduler.simulator.phase4_training_world import Phase4TrainingWorld, Phase4CohortConfig
    from oran_scheduler.simulator.service_aware_nr_grants import (
        NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion,
    )
    from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec, FlowPacketArrival
    from oran_scheduler.simulator.service_aware_downlink import DownlinkSchedulingDecision
    from oran_scheduler.phy.link_adaptation import LinkAdaptationConfig
    from oran_scheduler.schedulers.allocation import CellAllocation

    seeds=Phase4SeedPlan(20261103,'round5-fullband-geometry')
    geom=Phase4FrequencyGeometry(NRBandwidthPart(273,16))
    cfg=Phase4CohortConfig(injection_ttis=1,max_deadline_ttis=1,max_ack_delay_ttis=1)
    torch.cuda.reset_peak_memory_stats(0)
    free_bytes,_total=torch.cuda.mem_get_info(0)
    estimated=estimate_channel_bytes(batch=1,users=2,rx_ports=4,cells=21,
                         tx_ports=192,ofdm_symbols=1,subcarriers=geom.num_subcarriers)
    assert_microbatch_fits(estimated_channel_bytes=estimated,
                           available_gpu_bytes=free_bytes,max_fraction=.25)
    print('ROUND5_CHANNEL_BYTES_ESTIMATE',estimated,'GPU_FREE_BYTES',free_bytes)
    torch.cuda.synchronize(0)
    start=time.perf_counter()
    with torch.no_grad():
        topo=generate_topology(TopologyConfig(
            batch_size=1,num_rings=1,num_ut_per_sector=1,
            seed=seeds.seed(stream='topology') % (2**31),device=device,
        ))
        topo=subset_topology_ues(topology=topo,
                 global_ue_indices=torch.tensor([0,1],device=device,dtype=torch.long))
        chan=ChannelConfig(carrier_frequency_hz=4e9,subcarrier_spacing_hz=30e3,
                 num_rbs=273,subcarriers_per_rb=12,num_ofdm_symbols=1,
                 antenna_mode='paper',device=device,
                 seed=seeds.seed(stream='channel') % (2**31))
        h=FrequencyChannelRuntime(config=chan).generate(
            topology=topo,seed=chan.seed,batch_size=1).h_freq
        geom.validate_h(h)
        assert h.shape[3]==21 and h.shape[1]==2 and h.shape[-1]==3276
        print('ROUND5_GENERATED_H_SHAPE',tuple(h.shape))
        print('ROUND5_FREQ_SPANS',geom.sc_spans)
        power=dbm_to_watt(44.,precision=chan.precision,device=device)/chan.num_subcarriers
        noise=torch.as_tensor(BOLTZMANN_CONSTANT*294.*chan.subcarrier_spacing_hz,
                              dtype=torch.float32,device=device)
        p=float(power.detach().cpu()); n=float(noise.detach().cpu())
        serving=torch.tensor([[0,1]],dtype=torch.long,device=device)
        report=build_ragged_ideal_svd_report(
            reported_h_freq=h,serving_bs=serving,geometry=geom,
            tx_power_per_subcarrier_w=p,noise_power_per_subcarrier_w=n)
        la=LinkAdaptationConfig(device=device)
        # Link-abstraction sanity at one *fixed* MCS: channel quality may
        # change BLER, but cannot silently change the chosen coding rate.
        from oran_scheduler.phy.link_adaptation import create_link_adaptation_blocks
        phy_block,_illa=create_link_adaptation_blocks(la)
        fixed_mcs=torch.full((1,1),10,device=device,dtype=torch.int32)
        bad_sinr=torch.full((1,14,12,1,1),.01,device=device)
        good_sinr=torch.full_like(bad_sinr,100.)
        _,_,_,bad_bler,_=phy_block(mcs_index=fixed_mcs,sinr=bad_sinr,
              mcs_table_index=la.mcs_table_index,mcs_category=la.mcs_category)
        _,_,_,good_bler,_=phy_block(mcs_index=fixed_mcs,sinr=good_sinr,
              mcs_table_index=la.mcs_table_index,mcs_category=la.mcs_category)
        assert torch.all(torch.isfinite(bad_bler)) and torch.all(torch.isfinite(good_bler))
        assert torch.all(bad_bler>=good_bler-1e-6)
        assert torch.all((bad_bler>=0)&(bad_bler<=1))
        assert torch.all((good_bler>=0)&(good_bler<=1))
        print('ROUND5_FIXED_MCS_LOW_HIGH_TBLER',bad_bler.detach().cpu().tolist(),
              good_bler.detach().cpu().tolist())
        print('PHASE4_ROUND5_FIXED_MCS_BLER_SANITY_PASS')
        local={}
        for cell in range(21):
            packet=Phase4PacketWorld(num_ues=40,origin_cell_id=cell,
                flows=[QoSFlowSpec(0,'critical',1,10,pdb_ttis=1)],
                feedback_delay_ttis=1,max_transmissions=3,
                seed=seeds.seed(stream='decode',identity=cell) % (2**31))
            assembler=NRGrantAssembler(bandwidth=geom.bandwidth,
                    region=PDSCHDataRegion(),channel_num_prbs=273)
            def disallow_individual_link(*_args):
                raise RuntimeError('Joint physical barrier required')
            w=Phase4TrainingWorld(packet_world=packet,grants=assembler,
                class_by_flow={(0,'critical'):0},link_provider=disallow_individual_link,
                radio_provider=None,admitted_ues=[0],config=cfg,require_radio_for_step=False)
            local[cell]=LocalCell(w,{0:cell} if cell in (0,1) else {},la)
        network=Phase4JointWorld(local)
        network.reset(initial_arrivals={0:[FlowPacketArrival(0,'critical',12)],
                                        1:[FlowPacketArrival(0,'critical',12)]})
        rewards=[0.]*21
        for t in range(cfg.total_ttis):
            decisions={};tx={}
            for cell in range(21):
                alloc=torch.full((1,18),-1,device=device,dtype=torch.long)
                send=t==0 and cell in (0,1)
                if send:
                    alloc[0,0]=0
                    alloc[0,17]=0
                decisions[cell]=DownlinkSchedulingDecision(
                    CellAllocation(alloc), (0,) if cell in (0,1) else (),None)
                if send:
                    tx[cell]=freeze_transmitter_from_report(
                        allocation=decisions[cell].allocation,
                        candidate_ues=torch.tensor([cell],device=device,dtype=torch.long),
                        reported_csi=report,report_tti=0,decision_tti=t,
                        subcarriers_per_rbg=geom.nominal_sc_per_rbg,
                        rbg_subcarrier_spans=geom.sc_spans,
                        serving_cell_index=cell,tx_power_w=p,noise_power_w=n,
                        tti_duration_s=cfg.tti_duration_s)
                else:
                    tx[cell]=SilentCell(cell,t)
            if t==0:
                out=decode_coupled_frozen_plans(
                    transmissions=tx,current_h_freq=h,physical_tti=0)
                assert all([v.shape[1] for v in out[c].band_sinrs]==[192,12] for c in (0,1))
                reverse=decode_coupled_frozen_plans(
                    transmissions=dict(reversed(list(tx.items()))),
                    current_h_freq=h,physical_tti=0)
                assert all(torch.equal(x,y) for c in (0,1) for x,y in
                           zip(out[c].band_sinrs,reverse[c].band_sinrs))
                muted=dict(tx); muted[1]=SilentCell(1,0)
                no_neighbor=decode_coupled_frozen_plans(
                    transmissions=muted,current_h_freq=h,physical_tti=0)
                assert all(torch.all(no_neighbor[0].band_sinrs[k]>=out[0].band_sinrs[k]-1e-7)
                           for k in range(2))
                for cell in (0,1):
                    links=finalize_causal_whole_grant_links(plan=tx[cell],
                        outcome=out[cell],config=la)
                    grant=local[cell].world.grants.plan(
                        allocation=decisions[cell].allocation,
                        queue_ue_by_candidate=(0,),whole_links=links)
                    assert len(grant)==1 and grant[0].num_prbs==17
                    assert grant[0].assigned_rbgs==(0,17)
                    # A second grant using ONLY final RBG consumes one PRB.
                    last=torch.full((1,18),-1,device=device,dtype=torch.long)
                    last[0,17]=0
                    from oran_scheduler.simulator.service_aware_nr_grants import WholeGrantLink
                    last_link=links[0]
                    last_plan=local[cell].world.grants.plan(
                        allocation=CellAllocation(last),queue_ue_by_candidate=(0,),
                        whole_links={0:WholeGrantLink(0,(17,),last_link.mcs_index,
                                                     last_link.tbler,last_link.num_layers)})
                    assert last_plan[0].num_prbs==1
                print('PHASE4_ROUND5_REAL_SIONNA_273PRB_SPANS_PASS')
                print('PHASE4_ROUND5_REAL_SIONNA_COUPLED_ORDER_PASS')
            output=network.step(decisions=decisions,transmissions=tx,
                                current_h_freq=h,prefix_counts={0:8,1:8})
            assert output.physical_tti==t
            assert output.terminated==(t==cfg.total_ttis-1)
            for c in range(21):rewards[c]+=output.cells[c].reward
        for c in range(21):
            closed=local[c].world.closed
            assert closed is not None and len(closed.costs)==43
            assert closed.offered_bytes==(12 if c in (0,1) else 0)
            assert closed.timely_bytes+closed.failed_bytes==closed.offered_bytes
            assert abs(rewards[c]-closed.reward)<1e-12
        print('PHASE4_ROUND5_FULLBAND_PACKET_LEDGER_PASS')
    torch.cuda.synchronize(0)
    print('ROUND5_FULLBAND_GPU_ELAPSED_SECONDS',round(time.perf_counter()-start,3))
    print('ROUND5_FULLBAND_GPU_PEAK_ALLOCATED_BYTES',torch.cuda.max_memory_allocated(0))
    print('ROUND5_FULLBAND_GPU_PEAK_RESERVED_BYTES',torch.cuda.max_memory_reserved(0))
    print('ROUND5_REAL_SIONNA_FULLBAND_PASS')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    run(args.device)

if __name__=='__main__':
    main()
