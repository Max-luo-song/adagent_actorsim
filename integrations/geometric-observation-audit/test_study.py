import importlib.util,json,tempfile,unittest
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('study',Path(__file__).with_name('study.py'));s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
class Geometry(unittest.TestCase):
    def test_bottom_to_roof_corners(self):
        box=[10,0,-1,2,4,2,.4];corners=s.corners(box);self.assertAlmostEqual(corners[:,2].min(),-1);self.assertAlmostEqual(corners[:,2].max(),1);self.assertAlmostEqual(s.box_center(box)[2],0)
    def test_horizontal_ray_entry_is_front_not_center(self):
        b=[10,0,-1,2,4,2,0];t=s.box_entry(np.zeros(3),np.array([[1.,0,0]]),b);self.assertAlmostEqual(t[0],8);self.assertAlmostEqual(s.nearest_surface(np.zeros(3),b),8)
    def test_corrected_upper_half_is_inside(self):
        b=[10,0,0,2,4,2,0];r=s.box_entry(np.array([0,0,1.8]),np.array([[1.,0,0]]),b);self.assertAlmostEqual(r[0],8)
    def test_miss_and_behind_rejected(self):
        b=[10,0,-1,2,4,2,0];r=s.box_entry(np.zeros(3),np.array([[-1.,0,0],[0.,1,0]]),b);self.assertTrue(np.isinf(r).all())
    def test_center_bias_and_surface_bias_decompose(self):
        k=np.eye(3);world=np.array([[8.,0,0]]);pixel=np.array([[0.,0.]]);c2w=np.eye(4);c2w[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]];b=[[10,0,-1,2,4,2,0]]
        ray=s.actor_statistics(world,pixel,c2w,k,np.eye(4),b)[0];center=s.actor_statistics(world,pixel,c2w,k,np.eye(4),b,'center')[0];self.assertAlmostEqual(ray['median_abs_ray_surface_distance_bias_m'],0);self.assertAlmostEqual(center['median_abs_ray_surface_distance_bias_m'],2);self.assertEqual(ray['points_inside_obb'],1)
    def test_pose_shift_never_resolved_by_intrinsic_resize(self):
        other=np.eye(4);other[1,3]=.3;r=s.camera_alignment(np.eye(4),other);self.assertFalse(r['matched']);self.assertAlmostEqual(r['translation_m'],.3)
    def test_rotation_mismatch_rejected(self):
        other=np.eye(4);other[:3,:3]=s.Rotation.from_euler('z',.01).as_matrix();self.assertFalse(s.camera_alignment(np.eye(4),other)['matched'])
    def test_fixed_roi_plane_includes_outliers(self):
        y,x=np.mgrid[-4:4:20j,2:20:30j];points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)];points[-1,2]=1.;r=s.fit_plane(points);self.assertGreater(r['rmse_all_m'],.03);self.assertEqual(r['points'],600)
    def test_nearest_obb_occludes_far_actor(self):
        k=np.eye(3);c2w=np.eye(4);c2w[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]];actors=s.actor_statistics(np.array([[8.,0,0]]),np.array([[0.,0.]]),c2w,k,np.eye(4),[[10,0,-1,2,4,2,0],[20,0,-1,2,4,2,0]])
        self.assertEqual(actors[0]['target_ray_valid_points'],1);self.assertEqual(actors[1]['target_ray_valid_points'],0);self.assertIsNone(actors[1]['in_box_fraction'])
    def test_distance_is_from_ego_not_camera(self):
        c2w=np.eye(4);c2w[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]];c2w[:3,3]=[1,2,0]
        actor=s.actor_statistics(np.array([[8.,2,0]]),np.array([[0.,0.]]),c2w,np.eye(3),np.eye(4),[[10,2,-1,2,4,2,0]])[0];self.assertAlmostEqual(actor['median_ray_surface_distance_bias_m'],0)
    def test_box_input_is_not_shifted_in_place(self):
        box=[10,0,-1,2,4,2,0];before=box.copy();s.corners(box);s.corners(box);s.box_center(box);self.assertEqual(box,before)

class Runner(unittest.TestCase):
    def test_skip_export_rejects_missing_cache(self):
        rspec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('run.py'));runner=importlib.util.module_from_spec(rspec);rspec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory()as t:self.assertFalse(runner.cache_ready(Path(t)))
    def test_cache_bound_to_protocol(self):
        rspec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('run.py'));runner=importlib.util.module_from_spec(rspec);rspec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory()as t:
            p=Path(t);(p/'protocol.json').write_text('{"frames": [{"index":0}]}');(p/'native_export_status.json').write_text(json.dumps({'status':'completed','protocol_sha256':s.sha(p/'protocol.json')}));(p/'native_000.npz').write_bytes(b'');(p/'native_rgb_000.png').write_bytes(b'');self.assertTrue(runner.cache_ready(p));(p/'protocol.json').write_text('{}');self.assertFalse(runner.cache_ready(p))
if __name__=='__main__':unittest.main()
