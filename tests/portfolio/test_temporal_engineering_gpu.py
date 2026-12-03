"""Bounded CHPC physical checks. CUDA/Sionna are required, never auto-skipped."""
from dataclasses import replace
import torch
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.simulator.phase4_temporal_radio import TemporalRadio
from oran_scheduler.rl.portfolio.temporal_collection import collect_temporal


def test_absolute_time_matches_dense_sionna_cir_and_isolated_rng():
    p=TemporalProtocol(active_cells=1,users=2,prbs=273)
    r=TemporalRadio(p,9023,'cuda:0')
    torch.manual_seed(100)
    before=torch.cuda.get_rng_state().clone()
    a0,tau0=r._cir(0,0)
    a,tau=r._cir(0,5)
    ref,ref_tau=r._cir(0,5,dense=True)
    def relative(x,y):
        return float((x-y).abs().norm()/y.abs().norm().clamp_min(1e-20))
    assert relative(a,ref)<1e-4
    assert torch.allclose(tau,ref_tau) and torch.allclose(tau,tau0)
    assert relative(a,a0)>1e-4
    assert torch.equal(before,torch.cuda.get_rng_state())
    r.publish(2)
    old=r.report
    r.publish(3)
    assert r.report is old and r.report_key==0
    r.publish(4)
    assert r.report_key==2 and r.report is not old
    h=r.frame(4).read(0,(0,),3264,3276)
    assert tuple(h.shape)==(1,1,12,21,r.rx,r.tx) and torch.isfinite(h).all()


def test_pf_all_missing_full_band_real_grants_and_original_ledger():
    p=TemporalProtocol(active_cells=2,users=12,prbs=273,injection=1,deadline=3,ack_delay=1,
                       missing=1.,arrival_probability=0.)
    prices=torch.full((21,43),.1,dtype=torch.float64)
    class Observer:
        links=0
        def decoded(self,c,tx,outcome,links,retries):
            assert all(link.mcs_index==2 and link.num_layers==1 for link in links.values())
            self.links+=len(links)
        def transition(self,*args):pass
    observer=Observer()
    row,_=collect_temporal('PF',None,p,layout_seed=440,cohort_seed=444,
                     prices=prices,trace=observer,record=False)
    assert row['offered_bytes']==24*p.packet_bytes and row['scheduled_user_rbg_assignments']>0
    assert observer.links>0 and row['timely_bytes']+row['failed_bytes']==row['offered_bytes']


def test_21_active_cells_small_world_same_driver():
    p=TemporalProtocol(active_cells=21,users=1,injection=1,deadline=1,ack_delay=1)
    cells=set()
    class Observer:
        def decoded(self,c,tx,outcome,links,retries):
            if links:cells.add(c)
        def transition(self,*args):pass
    row,_=collect_temporal('PF',None,p,layout_seed=552,cohort_seed=661,prices=torch.zeros(21,43),
                           record=False,trace=Observer())
    assert cells==set(range(21))
    assert row['offered_bytes']==21*p.packet_bytes
