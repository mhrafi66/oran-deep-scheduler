from dataclasses import replace
import json
from pathlib import Path
import unittest
import numpy as np
from test_contract_stdlib import world,begin,execute
from oran_scheduler.simulator.phase4_packet_world import ArrivedFeedback,PacketRange
from oran_scheduler.simulator.service_aware_traffic import FlowPacketArrival
from oran_scheduler.simulator.phase4_temporal_protocol import TemporalProtocol
from oran_scheduler.rl.portfolio.p_filter import ParticleWeights,feedback_log_likelihood,report_log_likelihood
from oran_scheduler.rl.portfolio.p_calibration import summarize
from oran_scheduler.rl.portfolio.campaign_contract import validate_config


class FeedbackTests(unittest.TestCase):
    def prepare(self,ack=True):
        w=world(deadline=4,delay=2)
        begin(w,0,[FlowPacketArrival(0,'f',100)]);execute(w,{0:100},{0:0. if ack else 1.})
        begin(w,1);execute(w)
        return w,ArrivedFeedback(17,0,0,0,1,(PacketRange(0,0,100),),2,ack)

    def test_batched_duplicate_first_arrival_and_late_replay(self):
        w,e=self.prepare()
        p=w.begin_tti(tti_index=2,arrived_feedback=[e,e])
        self.assertEqual(p.arrived_feedback,(e,))
        self.assertEqual(w.totals()['acks'],1)
        execute(w)
        late=w.begin_tti(tti_index=3,arrived_feedback=[e])
        self.assertFalse(late.arrived_feedback or late.new_public_events)
        self.assertEqual(w.totals()['timely_original_bytes'],100)

    def test_contradiction_is_atomic_and_retryable(self):
        for field in [dict(ack=False),dict(ranges=(PacketRange(0,0,99),)),dict(attempt=2),
                      dict(cohort_seed=18),dict(due_tti=4),dict(ue=1)]:
            w,e=self.prepare()
            with self.assertRaises(ValueError):
                w.begin_tti(tti_index=2,arrived_feedback=[e,replace(e,**field)])
            self.assertEqual(w.totals()['acks'],0)
            self.assertEqual(w.begin_tti(tti_index=2).arrived_feedback,(e,))

    def test_old_nack_cannot_cancel_ack_for_retry(self):
        w,e=self.prepare(False)
        self.assertEqual(w.begin_tti(tti_index=2,arrived_feedback=[e]).nack_ues,(0,))
        execute(w,{0:100})
        w.begin_tti(tti_index=3,arrived_feedback=[e]);execute(w)
        e2=replace(e,sent_tti=2,attempt=2,due_tti=4,ack=True)
        p=w.begin_tti(tti_index=4,arrived_feedback=[e,e2])
        self.assertEqual(p.arrived_feedback,(e2,))
        self.assertEqual(w.totals()['nacks'],1)
        self.assertEqual(w.totals()['timely_original_bytes'],100)


class TemporalTests(unittest.TestCase):
    def test_original_840_identities_and_4624_clock(self):
        p=TemporalProtocol(active_cells=21,users=40,injection=4096,deadline=512,ack_delay=16,prbs=273)
        self.assertEqual(sum(len(x) for x in p.arrivals(7,0).values()),840)
        self.assertEqual(p.total,4624)
        self.assertFalse(p.arrivals(7,4096))
        self.assertEqual(p.arrivals(7,4),p.arrivals(7,4))
        self.assertNotEqual(p.arrivals(7,4),p.arrivals(8,4))

    def test_report_timestamp_does_not_advance_with_stale_cache(self):
        p=TemporalProtocol(report_age=2,report_period=4)
        self.assertEqual([p.report_time(t) for t in range(8)],[None,None,0,0,0,0,4,4])

    def test_full_and_temporal_configs_parse(self):
        for folder in ('temporal','full-scale'):
            for p in Path('configs',folder).glob('*.json'):
                cfg=validate_config(json.loads(p.read_text()))
                # Variants are named <architecture>_<variant>.json, e.g. X_credit.json.
                self.assertEqual(cfg['architecture'],p.stem.split('_')[0])
        cfg=json.loads(Path('configs/temporal/T.json').read_text())
        cfg['temporal']['injection']=4096
        with self.assertRaises(ValueError):validate_config(cfg)


class PublicInferenceTests(unittest.TestCase):
    def test_initial_ess_and_systematic_resampling(self):
        f=ParticleWeights(range(128));rng=np.random.default_rng(99)
        np.testing.assert_array_equal(f.update(np.zeros(128),rng,0),np.arange(128))
        self.assertAlmostEqual(f.diagnostics[-1]['ess'],128)
        concentrated=np.full(128,-1000.);concentrated[31]=0
        f.update(concentrated,rng,1)
        self.assertTrue(np.all(f.ids==31))
        self.assertEqual(f.diagnostics[-1]['ancestors'],1)
        self.assertAlmostEqual(np.exp(f.logw).sum(),1.)

    def test_likelihood_terms_and_inverse_outcomes(self):
        self.assertEqual(report_log_likelihood([3],[3],[1],[1],[0]),0)
        self.assertAlmostEqual(report_log_likelihood([3],[4],[1],[2],[.1]),-2+np.log(.1))
        self.assertAlmostEqual(np.exp(feedback_log_likelihood(.2,True)),.8)
        self.assertAlmostEqual(np.exp(feedback_log_likelihood(.2,False)),.2)

    def test_calibration_rejects_easy_or_vacuous_data(self):
        self.assertFalse(summarize([],[],[])['passed'])
        self.assertFalse(summarize([0]*40,[(1,1)]*8,[(0,0)]*8)['passed'])
        self.assertTrue(summarize([0]*40,[(1,1),(0,0)]*4,[(0,0)]*8,expected_cqi=40)['passed'])


class TrafficBeliefTests(unittest.TestCase):
    def test_future_traffic_depends_only_on_observed_prefix_and_independent_draws(self):
        from oran_scheduler.simulator.phase4_temporal_protocol import PosteriorTraffic
        p=TemporalProtocol(active_cells=1,users=3,injection=90,arrival_probability=.5)
        slots=[(None,None,{0:(FlowPacketArrival(0,'service',128),)}) for _ in range(50)]
        f=PosteriorTraffic(p,slots,19,41)
        fresh=PosteriorTraffic(p,slots,19,41)
        self.assertGreater(f.rates[0,0],f.rates[0,1])
        self.assertEqual([f(i) for i in range(51,90)],[fresh(i) for i in range(51,90)])
        self.assertFalse(f(90))
