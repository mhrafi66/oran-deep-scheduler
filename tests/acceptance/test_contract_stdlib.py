"""Executable packet/accounting/configuration regressions without Torch/Sionna.

These test real production packet/ledger/EDF functions, not a mocked PHY.
They establish neither neural optimizer correctness nor radio performance.
"""
import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import json

from oran_scheduler.simulator.phase4_packet_world import Phase4PacketWorld
from oran_scheduler.simulator.phase4_objective import Phase4ObjectiveLedger
from oran_scheduler.simulator.phase4_edf import edf_flow_packer
from oran_scheduler.simulator.service_aware_traffic import QoSFlowSpec,FlowPacketArrival
from oran_scheduler.simulator.service_aware_transmission import DownlinkTB
from oran_scheduler.utils.event_rng import event_uniform,event_seed
from oran_scheduler.rl.portfolio.campaign_contract import validate_config,require_full_scale_audit,source_fingerprint


def world(*,ues=1,deadline=3,delay=2,cap=None,seed=17):
    flows=[QoSFlowSpec(u,'f',1,10,pdb_ttis=deadline,expiry_policy='drop',max_queue_bytes=cap) for u in range(ues)]
    return Phase4PacketWorld(num_ues=ues,flows=flows,origin_cell_id=0,seed=seed,
                            feedback_delay_ttis=delay,max_transmissions=3)


def begin(w,t,arrivals=()):return w.begin_tti(tti_index=t,arrivals=arrivals)
def execute(w,amounts=None,errors=None):
    amounts=amounts or {};errors=errors or {}
    w.execute_tti(transport_blocks=tuple(DownlinkTB(u,max(64,a),errors.get(u,0.)) for u,a in amounts.items()),
                  planned_flow_bytes={(u,'f'):a for u,a in amounts.items()})


class PacketContracts(unittest.TestCase):
    def test_no_hidden_ack_information(self):
        good,bad=world(),world()
        for w,p in ((good,0.),(bad,1.)):
            begin(w,0,[FlowPacketArrival(0,'f',100)]);execute(w,{0:100},{0:p})
        self.assertEqual(begin(good,1),begin(bad,1))
        execute(good);execute(bad)
        self.assertNotEqual(begin(good,2),begin(bad,2))
        self.assertEqual(good.totals()['timely_original_bytes'],100)
        self.assertEqual(bad.totals()['timely_original_bytes'],0)

    def test_decode_before_deadline_ack_after_deadline(self):
        w=world(deadline=1,delay=2)
        begin(w,0,[FlowPacketArrival(0,'f',100)]);execute(w,{0:100})
        begin(w,1);execute(w)
        public=begin(w,2)
        self.assertEqual(sum(e.kind=='timely_completed' for e in public.new_public_events),1)
        self.assertEqual(w.totals()['timely_original_bytes'],100)
        execute(w);begin(w,3)
        self.assertEqual(w.totals()['timely_original_bytes'],100)

    def test_fragment_is_not_completion_reward(self):
        w=world(deadline=4);ledger=Phase4ObjectiveLedger(num_ues=1,class_by_flow={(0,'f'):0})
        rewards=[]
        for t in range(7):
            public=begin(w,t,[FlowPacketArrival(0,'f',100)] if t==0 else ())
            inc=ledger.accept(tti_index=t,events=public.new_public_events,
                             offer_lookup={r.offer.packet_id:r.offer for r in w.records()})
            rewards.append(inc.reward)
            execute(w,{0:60} if t==0 else {0:40} if t==2 else {})
        self.assertEqual(rewards[2],0.)
        self.assertAlmostEqual(rewards[4],.0008)
        self.assertAlmostEqual(sum(rewards),.0008)
        self.assertEqual(ledger.close(rows=w.records()).timely_bytes,100)

    def test_extra_ue_transmission_does_not_shift_target_rng(self):
        for seed in range(20):
            a,b=world(ues=2,seed=seed),world(ues=2,seed=seed)
            arrivals=[FlowPacketArrival(u,'f',100) for u in range(2)]
            begin(a,0,arrivals);begin(b,0,arrivals)
            execute(a,{0:100,1:100},{0:.5,1:.5});execute(b,{1:100},{1:.5})
            begin(a,1);begin(b,1);execute(a);execute(b)
            begin(a,2);begin(b,2)
            ar=[x for x in a.records() if x.offer.ue_index==1][0]
            br=[x for x in b.records() if x.offer.ue_index==1][0]
            self.assertEqual(ar.confirmed_bytes,br.confirmed_bytes)

    def test_overflow_stays_in_original_demand(self):
        w=world(cap=50);ledger=Phase4ObjectiveLedger(num_ues=1,class_by_flow={(0,'f'):0})
        public=begin(w,0,[FlowPacketArrival(0,'f',100)])
        inc=ledger.accept(tti_index=0,events=public.new_public_events,
                          offer_lookup={r.offer.packet_id:r.offer for r in w.records()})
        self.assertEqual(inc.offered_bytes,100);self.assertEqual(inc.failed_bytes,100)
        closed=ledger.close(rows=w.records())
        self.assertEqual(closed.offered_bytes,closed.failed_bytes)
        self.assertGreater(closed.costs[0],0)

    def test_reflected_debt_does_not_bank_surplus(self):
        w=world(deadline=10,delay=1);ledger=Phase4ObjectiveLedger(num_ues=1,class_by_flow={(0,'f'):0})
        for t in range(3):
            public=begin(w,t,[FlowPacketArrival(0,'f',100)] if t in (0,2) else ())
            ledger.accept(tti_index=t,events=public.new_public_events,
                          offer_lookup={r.offer.packet_id:r.offer for r in w.records()})
            execute(w,{0:100} if t==0 else {})
        self.assertEqual(ledger.demand_debt_bytes(0),80.)

    def test_global_packet_edf_across_flows(self):
        def packet(deadline,ident):return SimpleNamespace(deadline_tti=deadline,arrival_tti=0,packet_id=ident,eligible_unsent_bytes=100)
        flows=[SimpleNamespace(ue_index=0,key=(0,'a'),packets=(packet(5,0),packet(100,2))),
               SimpleNamespace(ue_index=0,key=(0,'b'),packets=(packet(6,1),))]
        public=SimpleNamespace(flows=flows,harq=())
        sized=[SimpleNamespace(plan=SimpleNamespace(ue_index=0),payload_capacity_bytes=200)]
        self.assertEqual(edf_flow_packer(public,sized),{(0,'a'):100,(0,'b'):100})

    def test_partial_packet_preserves_edf(self):
        def packet(deadline,ident):return SimpleNamespace(deadline_tti=deadline,arrival_tti=0,packet_id=ident,eligible_unsent_bytes=100)
        flows=[SimpleNamespace(ue_index=0,key=(0,'a'),packets=(packet(5,0),packet(100,2))),
               SimpleNamespace(ue_index=0,key=(0,'b'),packets=(packet(6,1),))]
        result=edf_flow_packer(SimpleNamespace(flows=flows,harq=()),
                              [SimpleNamespace(plan=SimpleNamespace(ue_index=0),payload_capacity_bytes=150)])
        self.assertEqual(result,{(0,'a'):100,(0,'b'):50})

    def test_invalid_retry_does_not_mutate(self):
        w=world(delay=1)
        begin(w,0,[FlowPacketArrival(0,'f',100)]);execute(w,{0:100},{0:1.})
        begin(w,1);before=w.records()
        with self.assertRaises(ValueError):execute(w,{0:90})
        self.assertEqual(w.records(),before)

    def test_event_key_separation_and_reproducibility(self):
        self.assertEqual(event_uniform(4,'decode',0,7,2),event_uniform(4,'decode',0,7,2))
        values={event_uniform(4,'decode',0,u,t) for u in range(10) for t in range(10)}
        self.assertEqual(len(values),100)
        self.assertTrue(all(0<=v<1 for v in values))
        self.assertNotEqual(event_seed(4,'decode',1,2),event_seed(4,'traffic',1,2))


class CampaignGates(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).resolve().parents[2]
        self.config=json.loads((self.root/'configs/acceptance/X.json').read_text())

    def test_all_twelve_configs_validate(self):
        for path in (self.root/'configs').glob('*/*.json'):validate_config(json.loads(path.read_text()))

    def test_algorithm_substitution_rejected(self):
        self.config['learner']='sampled_mpo'
        with self.assertRaises(ValueError):validate_config(self.config)

    def test_unknown_fields_rejected(self):
        self.config['fake_success']=True
        with self.assertRaises(ValueError):validate_config(self.config)

    def test_boolean_integer_rejected(self):
        self.config['epochs']=True
        with self.assertRaises(ValueError):validate_config(self.config)

    def test_stale_or_blocked_audit_never_launches(self):
        with tempfile.TemporaryDirectory() as temp:
            audit=Path(temp)/'audit.json'
            for verdict,sha in [('BLOCKED',source_fingerprint(self.root)),('PASS','stale')]:
                audit.write_text(json.dumps(dict(auditor='GPT-6 Astra',verdict=verdict,source_sha256=sha,unresolved_blockers=[])))
                with self.assertRaises(RuntimeError):require_full_scale_audit(self.root,audit)

    def test_fingerprint_changes_for_code_not_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'src').mkdir();(root/'docs').mkdir()
            code=root/'src/a.py';code.write_text('x=1\n');one=source_fingerprint(root)
            (root/'docs/report.md').write_text('audit result');self.assertEqual(one,source_fingerprint(root))
            code.write_text('x=2\n');self.assertNotEqual(one,source_fingerprint(root))


if __name__=='__main__':unittest.main()
