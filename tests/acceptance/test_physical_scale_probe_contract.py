"""Cheap finite-stage bounds; does not claim PHY runtime validation."""
import unittest
from oran_scheduler.rl.portfolio.physical_scale_probe import STAGES,stage_contract,stage_protocol


class CombinedPhysicalContract(unittest.TestCase):
    def test_allowed_stages_have_exact_target_dimensions(self):
        self.assertEqual(set(STAGES),{'21cell-radio','21cell-pool','21cell-fullband'})
        self.assertEqual([STAGES[k] for k in ('21cell-radio','21cell-pool','21cell-fullband')],
                         [(21,1,18),(21,40,18),(21,40,273)])
        for stage in STAGES:
            p=stage_protocol(stage)
            self.assertEqual(p.total,3)
            self.assertEqual(stage_contract(stage)['offered_packet_bytes'],
                             p.active_cells*p.users*p.packet_bytes)
            self.assertEqual(stage_contract(stage)['admitted_ue_identities'],21*p.users)

    def test_unbounded_world_sizes_cannot_be_passed_through(self):
        for value in ('full','custom','4096','21x40x273',''):
            with self.assertRaises(ValueError):
                stage_protocol(value)

if __name__=='__main__':unittest.main()
