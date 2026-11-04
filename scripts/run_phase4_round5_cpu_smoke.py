"""Round 5 geometry/memory/seed diagnostic without Sionna imports."""
from oran_scheduler.simulator.phase4_frequency_geometry import Phase4FrequencyGeometry
from oran_scheduler.simulator.service_aware_nr_grants import NRBandwidthPart, NRGrantAssembler, PDSCHDataRegion, WholeGrantLink
from oran_scheduler.simulator.phase4_experiment_provenance import Phase4SeedPlan, estimate_channel_bytes
from oran_scheduler.schedulers.allocation import CellAllocation
import torch


def run():
    geometry=Phase4FrequencyGeometry(NRBandwidthPart(273,16))
    spans=geometry.sc_spans
    assert len(spans)==18 and len(set(v for v in spans))==18
    assert spans[17]==(3264,3276) and spans[16]==(3072,3264)
    assert sum(b-a for a,b in spans)==3276
    print('ROUND5_273PRB_GEOMETRY_PASS')
    alloc=torch.full((1,18),-1,dtype=torch.long)
    alloc[0,0]=alloc[0,17]=0
    def fake_tbs(specs):
        return [max(8,8 * ((re*layers)//16)) for _,re,layers in specs]
    grants=NRGrantAssembler(bandwidth=geometry.bandwidth,
         region=PDSCHDataRegion(),channel_num_prbs=273,tbs_backend=fake_tbs)
    plans=grants.plan(allocation=CellAllocation(alloc),queue_ue_by_candidate=(0,),
         whole_links={0:WholeGrantLink(0,(0,17),0,0.,1)})
    assert len(plans)==1 and plans[0].num_prbs==17
    sizes=grants.size(plans)
    assert len(sizes)==1 and sizes[0].payload_capacity_bytes>=0
    alloc[0,0]=-1
    last=grants.plan(allocation=CellAllocation(alloc),queue_ue_by_candidate=(0,),
         whole_links={0:WholeGrantLink(0,(17,),0,0.,1)})
    assert last[0].num_prbs==1 and last[0].data_re==grants.region.data_re_per_prb
    print('ROUND5_LAST_RBG_1PRB_GRANT_PASS')
    seed=Phase4SeedPlan(20261103, 'round5-fullband-geometry')
    assert seed.seed(stream='channel')==seed.seed(stream='channel')
    assert seed.seed(stream='channel')!=seed.seed(stream='decode')
    raw=estimate_channel_bytes(batch=1,users=2,rx_ports=4,
         cells=21,tx_ports=192,ofdm_symbols=1,subcarriers=3276)
    print('ROUND5_TWO_UE_21BS_RAW_CHANNEL_BYTES',raw)
    print('ROUND5_REPRODUCIBILITY_METADATA_PASS')
    print('ROUND5_CPU_SMOKE_PASS')


if __name__=='__main__':
    run()
