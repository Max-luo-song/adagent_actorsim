"""Model boundary, front scan coverage and live/replay parity, using CPU data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import copy
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from sensor_contracts import configuration
from optional_sensors import beams, Recorder
from sensor_packets import PointCloudSource, to_model_input, load_frame, validate_frame
import test_sensors as fixtures
from platform_io import read, LOCAL
from platform_catalog import Catalog
from platform_contracts import compile_task

class Packets(unittest.TestCase):
    def session(self):
        return types.SimpleNamespace(spec=types.SimpleNamespace(fps=10),generation='session-a',revision=1,backend=object())
    def source(self):
        return PointCloudSource(dict(enabled=True,provider='camera_depth_pointcloud_v1',camera_pixel_stride=1))
    def test_forward_beams_cover_declared_sector_without_rear_returns(self):
        c=configuration(dict(enabled=True,scan_mode='forward',forward_fov_deg=100,channels=3,azimuth_samples=51))
        rays=beams(c).reshape(3,51,3)
        angles=np.rad2deg(np.arctan2(rays[:,:,1],rays[:,:,0]))
        np.testing.assert_allclose(angles[:,0],-50);np.testing.assert_allclose(angles[:,-1],50)
        self.assertTrue((rays[:,:,0]>0).all())
        cloud=self.scan(c)
        self.assertEqual(len(cloud.data['range_m']),153)
        self.assertTrue((cloud.data['xyz_sensor'][:,0]>0).all())
        self.assertEqual(cloud.metadata['scan_mode'],'forward')
    def scan(self,c):
        views=fixtures.cube()
        for v in views:v['layer_selection']=[]
        with patch('optional_sensors.render_cube',return_value=views):
            return PointCloudSource(c).capture(self.session(),fixtures.Sensors().packet())
    def test_default_full_scan_matches_previous_angular_sampling(self):
        c=configuration();rays=beams(c).reshape(c['channels'],c['azimuth_samples'],3)
        az=np.arctan2(rays[0,:,1],rays[0,:,0])
        np.testing.assert_allclose(az,np.linspace(-np.pi,np.pi,c['azimuth_samples'],endpoint=False),atol=1e-7)
    def test_disabled_sensor_has_no_backend_or_files_dependency(self):
        self.assertIsNone(PointCloudSource().capture(None,None))
        self.assertIsNone(to_model_input(None))
    def test_live_transform_and_clock_guards(self):
        packet=fixtures.Sensors().packet();before=copy.deepcopy(packet)
        frame=self.source().capture(self.session(),packet)
        sensor=to_model_input(frame,coordinates='sensor')['points'][4]
        ego=to_model_input(frame,coordinates='ego',expected_source_frame=10,expected_generation='session-a',expected_revision=1)['points'][4]
        world=to_model_input(frame,coordinates='world')['points'][4]
        np.testing.assert_allclose(sensor,[0,0,8.2],atol=1e-6)
        np.testing.assert_allclose(ego,[0,0,10],atol=1e-6)
        np.testing.assert_allclose(world,[20,0,10],atol=1e-6)
        np.testing.assert_array_equal(packet['ego_to_world'],before['ego_to_world'])
        for args in [dict(features=['x','y','z','intensity']),dict(coordinates='lidar'),dict(expected_source_frame=11),dict(expected_generation='old'),dict(expected_revision=0)]:
            with self.subTest(args=args),self.assertRaises(ValueError):to_model_input(frame,**args)
    def test_empty_observation_distinct_from_disabled(self):
        packet=fixtures.Sensors().packet();packet['cameras']['front']['depth_alpha'][:]=0
        frame=self.source().capture(self.session(),packet)
        self.assertEqual(to_model_input(frame)['points'].shape,(0,3))
    def test_replay_parity_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as d:
            config=self.source().config;packet=fixtures.Sensors().packet()
            receipt=Recorder(config,d).record(self.session(),packet)
            recorded=load_frame(Path(d)/'0000/receipt.json')
            live=self.source().capture(self.session(),packet)
            np.testing.assert_array_equal(to_model_input(recorded)['points'],to_model_input(live)['points'])
            Path(receipt['points']['path']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):load_frame(Path(d)/'0000/receipt.json')
    def test_invalid_clock_pose_and_scan_alignment_fail(self):
        frame=self.source().capture(self.session(),fixtures.Sensors().packet())
        frame.data['source_frame']=np.asarray(10.5)
        with self.assertRaises(ValueError):validate_frame(frame)
        packet=fixtures.Sensors().packet();packet['ego_to_world'][0,0]=2
        with self.assertRaises(ValueError):self.source().capture(self.session(),packet)
        frame=self.scan(configuration(dict(enabled=True,channels=2,azimuth_samples=16)))
        frame.data['ray_index']=frame.data['ray_index'][1:]
        with self.assertRaises(ValueError):validate_frame(frame)
    def test_record_can_reuse_live_frame_and_reject_other_generation(self):
        frame=self.source().capture(self.session(),fixtures.Sensors().packet())
        with tempfile.TemporaryDirectory() as d, patch('sensor_packets.PointCloudSource.capture',side_effect=AssertionError('must reuse')):
            r=Recorder(self.source().config,d).record(self.session(),fixtures.Sensors().packet(),frame=frame)
            self.assertEqual(r['packet_metadata']['coverage'],'camera_fov')
        frame.metadata['generation']='stale'
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'does not match'):
            Recorder(self.source().config,d).record(self.session(),fixtures.Sensors().packet(),frame=frame)
    def test_reject_bad_modes_and_compile_forward_example(self):
        for c in [dict(scan_mode='none'),dict(forward_fov_deg=0),dict(forward_fov_deg=True),dict(forward_fov_deg=181),dict(scan_mode='forward',provider='camera_depth_pointcloud_v1')]:
            with self.subTest(c=c),self.assertRaises(ValueError):configuration(c)
        task=read(LOCAL/'examples/cutin_lidar_forward_30.json')
        calls=compile_task(task,Catalog())['module_calls']
        self.assertEqual(next(c for c in calls if c['module']=='optional_pointcloud_recorder')['configuration']['scan_mode'],'forward')

if __name__=='__main__':unittest.main()
