"""Synthetic checks of attribution arithmetic, not experimental observations."""
import unittest
import numpy as np
from analyze_angular_tail import attribution

class TailAttribution(unittest.TestCase):
    def test_l1_and_squared_contributions_are_distinct(self):
        e=np.array([1.,-2.,10.]);r=attribution(e,np.array([False,False,True]))
        self.assertAlmostEqual(r['abs_error_fraction'],10/13)
        self.assertAlmostEqual(r['squared_error_fraction'],100/105)
        self.assertEqual(r['count'],1)
    def test_disjoint_groups_sum_to_total(self):
        e=np.array([1.,-2.,3.,-20.]);a=attribution(e,np.array([True,True,False,False]));b=attribution(e,np.array([False,False,True,True]))
        self.assertAlmostEqual(a['abs_error_fraction']+b['abs_error_fraction'],1.)
        self.assertAlmostEqual(a['squared_error_fraction']+b['squared_error_fraction'],1.)
    def test_empty_group_is_not_a_zero_error_measurement(self):
        r=attribution(np.array([1.,2.]),np.array([False,False]))
        self.assertEqual(r['count'],0);self.assertIsNone(r['mae_m']);self.assertEqual(r['abs_error_fraction'],0.)

if __name__=='__main__':unittest.main()
