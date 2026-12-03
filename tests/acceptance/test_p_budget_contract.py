import unittest
from oran_scheduler.rl.portfolio.p_budget import estimate_p_budget, label_root_indices


class PlannerCostContract(unittest.TestCase):
    def test_evenly_spaced_no_future_roots(self):
        indices=label_root_indices()
        self.assertEqual(len(indices),128)
        self.assertEqual(len(set(indices)),128)
        self.assertGreaterEqual(min(indices),2)
        self.assertLess(max(indices),2048)
        gaps=[b-a for a,b in zip(indices,indices[1:])]
        self.assertLessEqual(max(gaps)-min(gaps),1)

    def test_scenario_count_includes_repeated_prefix_reconstruction(self):
        cost=estimate_p_budget()
        self.assertEqual(cost.proposals*cost.search_scenarios+
                         cost.validation_finalists*cost.validation_scenarios,320)
        indices=label_root_indices()
        self.assertEqual(cost.historical_replay_ttis,sum(indices)*(8+8))
        self.assertEqual(cost.physical_lookahead_ttis,
                         320*sum(min(16,4624-t) for t in indices))
        self.assertEqual(cost.prior_likelihood_boundaries_upper,(indices[-1]+1)*128)
        self.assertGreater(cost.historical_replay_ttis,cost.physical_lookahead_ttis)

    def test_tiny_protocol_is_not_mislabeled_full_design(self):
        with self.assertRaises(ValueError):
            label_root_indices(actual_ttis=3,labels=128)
        with self.assertRaises(ValueError):
            estimate_p_budget(lookahead=17)

if __name__=='__main__':unittest.main()
