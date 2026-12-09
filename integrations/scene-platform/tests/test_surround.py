"""CPU geometry, pre-rasterization selection and recorder integrity tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy
import types
import tempfile
import unittest
import numpy as np
import torch
from sensor_layers import select_layers, FIELDS
from sensor_contracts import configuration as scan_config
from surround_contracts import configuration, YAWS, NAMES
from surround_sensors import render_views, Recorder, summarize
from platform_io import read, LOCAL
from platform_contracts import compile_task
from platform_catalog import Catalog

class Trainer:
    def __init__(self):
        self.gaussian_classes = dict(Background=0, RoadNodes=1, RigidNodes=2)
        self.pts_labels = torch.tensor([99])
        self.dynamic_pts_mask = torch.tensor([True])
        self.actor = torch.tensor([2., 0., 0.])
    def collect_gaussians(self):
        # Static background behind an actor, road and appended managed asset.
        means = torch.tensor([[10., 0., 0.], [0., 0., -1.], [2., 0., 0.], [1., 0., 0.]])
        self.pts_labels = torch.tensor([0, 1, 2, 3])
        self.dynamic_pts_mask = self.pts_labels > 1
        self.managed_last_point_count = 1
        return types.SimpleNamespace(**{key: means.clone() for key in FIELDS}), torch.tensor([False, True, False, False])

def backend():
    camera = types.SimpleNamespace(intrinsics=torch.eye(3)[None], distortions=None, unique_img_idx=torch.tensor([0, 1]))
    b = types.SimpleNamespace(torch=torch, frames=2, cameras_data={i: camera for i in range(3)}, _last='original', trainer=Trainer())
    def render(pose, timestamp):
        gs, freeze = b.trainer.collect_gaussians()
        views = {}
        for slot, name in enumerate(['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']):
            cam = b.cameras_data[slot]
            # Synthetic rasterizer: actor obscures background until removed.
            value = int(gs._means[gs._means[:, 0]>0, 0].min())
            views[name] = dict(rgb=np.full((cam.HEIGHT, cam.WIDTH, 3), value, np.uint8),
                               K=cam.intrinsics[0].numpy(), camera_to_world=pose@cam.cam_to_ego)
        b._last = 'rendered'
        return dict(cameras=views)
    b.render = render
    return b

class Surround(unittest.TestCase):
    def test_pre_raster_selection_removes_native_and_managed_and_restores_cache(self):
        b = backend(); t = b.trainer; labels = t.pts_labels; mask = t.dynamic_pts_mask; actor = t.actor
        with select_layers(b, 'background_only') as audit:
            gs, freeze = t.collect_gaussians()
            self.assertEqual(len(gs._means), 2)
            self.assertEqual(freeze.tolist(), [False, True])
            self.assertEqual(t.pts_labels.tolist(), [0, 1])
            self.assertEqual(audit[0]['excluded_points'], 2)
            self.assertEqual(t.managed_last_point_count, 0)
        self.assertIs(t.pts_labels, labels); self.assertIs(t.dynamic_pts_mask, mask)
        self.assertIs(t.actor, actor); self.assertNotIn('collect_gaussians', vars(t))
        self.assertFalse(hasattr(t, 'managed_last_point_count'))

    def test_fault_restores_layer_binding_and_camera_rig(self):
        b = backend(); cameras = b.cameras_data; labels = b.trainer.pts_labels
        def fail(*args):
            b.trainer.collect_gaussians()
            raise RuntimeError('raster failure')
        b.render = fail
        with self.assertRaisesRegex(RuntimeError, 'raster failure'):
            render_views(b, np.eye(4), 0., configuration(dict(scene_layers='background_only')))
        self.assertIs(b.cameras_data, cameras); self.assertEqual(b._last, 'original')
        self.assertIs(b.trainer.pts_labels, labels); self.assertNotIn('collect_gaussians', vars(b.trainer))

    def test_six_cameras_handedness_mount_yaw_and_background_occlusion(self):
        b = backend(); cameras = b.cameras_data
        c = configuration(dict(width=64, height=32))
        pose = np.eye(4); pose[0, 3] = 23
        views, _ = render_views(b, pose, 1., c)
        self.assertEqual([v['name'] for v in views], NAMES)
        for v, yaw in zip(views, YAWS):
            r = v['camera_to_world'][:3, :3]
            self.assertAlmostEqual(np.linalg.det(r), 1.)
            np.testing.assert_allclose(r[:, 2], [np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0], atol=1e-7)
            np.testing.assert_allclose(v['camera_to_world'][:3, 3], [23, 0, 1.8])
            self.assertEqual(v['rgb'][0, 0, 0], 1)
        c['scene_layers'] = 'background_only'
        background, audit = render_views(b, pose, 1., c)
        self.assertTrue(all(v['rgb'][0, 0, 0]==10 for v in background))
        self.assertEqual(len(audit), 2)
        self.assertIs(b.cameras_data, cameras); self.assertEqual(b._last, 'original')

    def test_configuration_and_compilation(self):
        for value in [dict(horizontal_fov_deg=59), dict(width=True), dict(scene_layers='actors'), dict(provider='physical_camera'), dict(sensor_to_ego=np.zeros((4,4)).tolist())]:
            with self.subTest(value=value), self.assertRaises(ValueError):configuration(value)
        with self.assertRaises(ValueError):scan_config(dict(scene_layers='background_only', provider='camera_depth_pointcloud_v1'))
        task = read(LOCAL/'examples/cutin_30.json')
        task['sensors'] = dict(surround_rgb=dict(enabled=True), lidar=dict(enabled=True,scene_layers='background_only'))
        modules = [m['module'] for m in compile_task(task, Catalog())['module_calls']]
        self.assertIn('virtual_surround_rgb_recorder', modules)
        self.assertIn('optional_pointcloud_recorder', modules)

    def test_default_disabled_and_recorded_assets_verified_against_report(self):
        with tempfile.TemporaryDirectory() as d:
            disabled = Recorder(None, Path(d)/'disabled')
            self.assertIsNone(disabled.record(None, {})); disabled.flush()
            self.assertFalse(disabled.out.exists())
            task = dict(edits=[{}], sensors=dict(surround_rgb=dict(enabled=True,width=64,height=32)))
            b = backend(); session = types.SimpleNamespace(backend=b, spec=types.SimpleNamespace(fps=10), generation='g1', revision=1)
            packet = dict(source_frame=10,timestamp_s=1.,ego_to_world=np.eye(4),model_cache_token='g1:1')
            r = Recorder(task['sensors']['surround_rgb'], Path(d)/'surround_rgb').record(session,packet)
            self.assertEqual(len(r['images']), 6); self.assertFalse(r['feeds_UniAD']); self.assertFalse(r['feeds_controller'])
            with np.load(r['calibration']['path']) as data:
                self.assertEqual(data['camera_to_world'].shape, (6,4,4))
            report = dict(initial_context=dict(source_frame=10), observations=[dict(index=0)])
            result = summarize(task,d,report)
            self.assertTrue(result['checks_passed'])
            Path(r['images'][0]['path']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):summarize(task,d,report)

if __name__=='__main__':unittest.main()
