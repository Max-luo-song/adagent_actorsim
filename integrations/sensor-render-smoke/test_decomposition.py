"""Analytic pixel conventions and scoped diagnostics; not scene measurements."""
import unittest
import numpy as np
from decompose_alignment import sample_image,resample_cube
from scan_options import matched_angular_eps,scan_eps_only
from sensor_contracts import configuration
from optional_sensors import FACE_DIRECTIONS,face_rotation

class Decomposition(unittest.TestCase):
    def test_half_pixel_sampling_and_affine_interpolation(self):
        a=np.arange(16,dtype=float).reshape(4,4)
        values,valid=sample_image(a,np.array([[.5,.5],[1.5,2.5]]),offset=.5)
        np.testing.assert_array_equal(values,[0,9]);self.assertTrue(valid.all())
        values,valid=sample_image(a,np.array([[1.,1.]]),mode='bilinear',offset=.5)
        self.assertAlmostEqual(values[0],2.5)
    def test_same_ray_cross_resolution_index_is_exact(self):
        low=np.arange(128)
        np.testing.assert_allclose((low+.5-63.5)/64,(4*low+3+.5-255.5)/256)
    def test_angular_variance_preserved(self):
        value=matched_angular_eps(512,1042.)
        self.assertAlmostEqual(value/256**2,.3/1042**2)
        with self.assertRaises(ValueError):matched_angular_eps(512,0.)
    def test_scan_only_option_restored_after_failure(self):
        class Trainer:
            def render_gaussians(self,**kwargs):return kwargs
        t=Trainer()
        self.assertNotIn('eps2d',t.render_gaussians())
        with self.assertRaises(RuntimeError):
            with scan_eps_only(t,.018):
                self.assertEqual(t.render_gaussians()['eps2d'],.018)
                raise RuntimeError('injected')
        self.assertNotIn('render_gaussians',vars(t));self.assertNotIn('eps2d',t.render_gaussians())
    def test_bilinear_cube_never_interpolates_invalid_corner(self):
        n=32;k=np.array([[16.,0,15.5],[0,16.,15.5],[0,0,1.]])
        views=[dict(depth=np.full((n,n),10.),depth_alpha=np.ones((n,n)),K=k) for _ in range(6)]
        c=configuration(dict(enabled=True,channels=1,azimuth_samples=16,elevation_min_deg=0,elevation_max_deg=0))
        okay=resample_cube(views,c,'bilinear',.5)
        self.assertGreater(len(okay['xyz_sensor']),0)
        for v in views:v['depth_alpha'][:]=0
        self.assertEqual(len(resample_cube(views,c,'bilinear',.5)['xyz_sensor']),0)

if __name__=='__main__':unittest.main()
