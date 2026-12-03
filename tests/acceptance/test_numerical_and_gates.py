"""Production NumPy return kernels and adversarial acceptance-gate cases."""
import copy
import unittest
import numpy as np
from oran_scheduler.rl.portfolio.numerical_targets import physical_component_gae
from oran_scheduler.rl.portfolio.acceptance_checks import validate_learning_evidence,assert_held_out


class NumericalReturns(unittest.TestCase):
    def test_lambda_one_equals_monte_carlo_for_arbitrary_baselines(self):
        rng=np.random.default_rng(15);r=rng.normal(size=(9,21,44));v=rng.normal(size=(10,21,44));v[-1]=0
        a,g=physical_component_gae(r,v,trace_lambda=1.)
        mc=np.cumsum(r[::-1],axis=0)[::-1]
        np.testing.assert_allclose(g,mc,atol=1e-13)
        np.testing.assert_allclose(a,mc-v[:-1],atol=1e-13)

    def test_internal_prefixes_telescope_without_extra_discount(self):
        rng=np.random.default_rng(93);r=rng.normal(size=(6,21,44));v=rng.normal(size=(7,21,44));v[-1]=0
        _,g=physical_component_gae(r,v,trace_lambda=.95)
        # Independent augmented-chain Bellman/GAE oracle. Each physical TTI
        # has a different number of arbitrary internal prefix value functions.
        prefixes=[np.concatenate((v[t:t+1],rng.normal(size=(1+t%4,21,44)))) for t in range(6)]
        next_adv=np.zeros((21,44))
        for t in range(5,-1,-1):
            states=prefixes[t];running=r[t]+v[t+1]-states[-1]+.95*next_adv
            np.testing.assert_allclose(states[-1]+running,g[t],atol=1e-13)
            for j in range(len(states)-2,-1,-1):
                running=states[j+1]-states[j]+running # gamma_int=lambda_int=1
                np.testing.assert_allclose(states[j]+running,g[t],atol=1e-13)
            next_adv=running

    def test_lambda_zero_retains_nonterminal_bootstrap(self):
        r=np.array([2.,3.]);v=np.array([9.,8.,7.])
        a,g=physical_component_gae(r,v,trace_lambda=0,terminal=False)
        np.testing.assert_equal(g,[10.,10.]);np.testing.assert_equal(a,[1.,2.])
        with self.assertRaises(ValueError):physical_component_gae(r,v,terminal=True)

    def test_all_21_cell_scalarization_commutes_with_gae(self):
        rng=np.random.default_rng(99);r=rng.normal(size=(8,21,44));v=rng.normal(size=(9,21,44));v[-1]=0
        duals=rng.uniform(size=(21,43))
        scalar=lambda x:(x[...,0]-(x[...,1:]*duals).sum(-1)).mean(-1)
        a,g=physical_component_gae(r,v)
        sa,sg=physical_component_gae(scalar(r),scalar(v))
        np.testing.assert_allclose(sa,scalar(a),atol=1e-13)
        np.testing.assert_allclose(sg,scalar(g),atol=1e-13)

    def test_physical_tick_is_not_multiplied_by_internal_decisions(self):
        _,g=physical_component_gae(np.array([0.,1.]),np.zeros(3))
        np.testing.assert_equal(g,np.array([.95,1.]))

    def test_bad_shapes_and_nonfinite_rejected(self):
        for r,v,lam in [([1],[0],.95),([1],[0,0],float('nan')),([1],[float('inf'),0],.95),([1],[0,0],1.01)]:
            with self.assertRaises(ValueError):physical_component_gae(r,v,trace_lambda=lam)


def evidence(arch='X'):
    return dict(schema='phase4-integrated-v2',config=dict(architecture=arch),reports=[
        dict(cohort=i,seed=11+i,update=dict(actor=[dict(accepted=True,changed_parameter_tensors=2,gradient_norm=.4,policy_loss=.5)],
             critic=[dict(changed_parameter_tensors=2,loss=.1,gradient_norm=.2)],
             frozen_value_absmax=.03,genuine_subset_decisions=2,
             q_parameter_tensors_changed=3,q_loss=.1,genuine_policy_atoms=2)) for i in range(2)])


class AcceptanceGates(unittest.TestCase):
    def test_accepts_necessary_learning_evidence_for_native_paths(self):
        for arch in 'RSWXT':self.assertEqual(validate_learning_evidence(evidence(arch))['accepted_fresh_cohorts'],2)

    def test_rejected_or_unchanged_actor_does_not_pass(self):
        for key,value in [('accepted',False),('changed_parameter_tensors',0)]:
            report=evidence()
            for row in report['reports']:row['update']['actor'][0][key]=value
            with self.assertRaises(ValueError):validate_learning_evidence(report)

    def test_zero_or_untrained_critic_does_not_pass(self):
        for key,value in [('changed_parameter_tensors',0),('loss',float('nan')),('gradient_norm',0)]:
            report=evidence()
            for row in report['reports']:row['update']['critic'][0][key]=value
            with self.assertRaises(ValueError):validate_learning_evidence(report)
        report=evidence();report['reports'][0]['update']['frozen_value_absmax']=0
        with self.assertRaises(ValueError):validate_learning_evidence(report)

    def test_s_requires_updated_q_and_actor(self):
        report=evidence('S');report['reports'][0]['update']['q_parameter_tensors_changed']=0
        with self.assertRaises(ValueError):validate_learning_evidence(report)

    def test_s_momentum_or_empty_support_cannot_qualify(self):
        for field in ('genuine_policy_atoms','gradient_norm','policy_loss'):
            for value in (0.,float('nan')) if field!='genuine_policy_atoms' else (0,):
                result=evidence('S')
                for row in result['reports']:
                    u=row['update']
                    (u if field=='genuine_policy_atoms' else u['actor'][0])[field]=value
                with self.assertRaises(ValueError):validate_learning_evidence(result)

    def test_t_deterministic_subset_cannot_pass(self):
        report=evidence('T')
        for row in report['reports']:row['update']['genuine_subset_decisions']=0
        with self.assertRaisesRegex(ValueError,'stochastic selector'):validate_learning_evidence(report)

    def test_p_and_single_fresh_cohort_cannot_pass(self):
        with self.assertRaises(ValueError):validate_learning_evidence(evidence('P'))
        report=evidence();report['reports'][1]['seed']=report['reports'][0]['seed']
        with self.assertRaises(ValueError):validate_learning_evidence(report)

    def test_eval_rejects_train_dual_and_repeated_seeds(self):
        config={'seed':100}
        for seeds in ([100],[1109],[500100],[999,999]):
            with self.assertRaises(ValueError):assert_held_out(seeds,config,3)
        assert_held_out([901,902],config,3)


if __name__=='__main__':unittest.main()
