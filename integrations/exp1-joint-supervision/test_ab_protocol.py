import unittest
import numpy as np
from ab_protocol import protocol, depth_statistics


class ProtocolChecks(unittest.TestCase):
    def test_time_split_and_balanced_budget(self):
        p = protocol()
        self.assertEqual(len(p['train_frames']),179)
        self.assertEqual(len(p['test_frames']),19)
        self.assertFalse(set(p['train_frames']) & set(p['test_frames']))
        self.assertNotIn(0,p['train_frames'])
        self.assertEqual(len(p['training_samples']),60)
        for n in [p['pilot_steps'],p['short_steps']]:
            self.assertEqual([sum(c==k for f,c in p['training_samples'][:n]) for k in range(3)],[n//3]*3)
            self.assertTrue(all(f in p['train_frames'] for f,c in p['training_samples'][:n]))
        self.assertEqual(len(p['test_samples']),57)
        self.assertEqual(len(p['novel_samples']),18)
        self.assertTrue(all(f in p['test_frames'] for f,c,y in p['novel_samples']))

    def test_tail_is_retained(self):
        x = np.array([0.]*99+[100.])
        result = depth_statistics(x)
        self.assertEqual(result['points'],100)
        self.assertAlmostEqual(result['mae_m'],1.)
        self.assertAlmostEqual(result['rmse_m'],10.)
        with self.assertRaises(ValueError):
            depth_statistics([1.,float('nan')])
        with self.assertRaises(ValueError):
            depth_statistics([])


if __name__=='__main__':
    unittest.main()
