import unittest
import clean_ab as clean


def fixture():
    omega = clean.base.OmegaConf
    cfg = omega.merge(omega.load(clean.base.F/'configs/omnire_visual.yaml'),
                      omega.load(clean.base.F/'configs/datasets/waymo/3cams.yaml'))
    cfg.data.lidar_source.load_lidar = False
    cfg.data.pixel_source.load_objects = False
    cfg.data.pixel_source.load_smpl = False
    return cfg


class CleanConfigChecks(unittest.TestCase):
    def test_rgb_depth_only_loss_config_gets_constructor_schema(self):
        omega = clean.base.OmegaConf
        cfg = omega.create(dict(trainer=dict(losses=dict(rgb=dict(w=.8),ssim=dict(w=.2),depth=dict(w=.01)))))
        result = clean.complete_trainer_config(cfg)
        self.assertEqual(result.trainer.losses.mask.opacity_loss_type,'bce')
        self.assertEqual(result.trainer.losses.mask.w,0.)
        self.assertEqual(result.trainer.losses.depth.loss_type,'l1')
        self.assertIs(result.trainer.losses.depth.normalize,False)
        self.assertIsNone(result.trainer.losses.road)
        self.assertIsNone(result.trainer.losses.affine)
        self.assertNotIn('mask',cfg.trainer.losses)

    def test_explicit_no_depth_stays_disabled(self):
        cfg = clean.base.OmegaConf.create(dict(trainer=dict(losses=dict(depth=None,mask=None))))
        result = clean.complete_trainer_config(cfg)
        self.assertIsNone(result.trainer.losses.depth)
        self.assertEqual(result.trainer.losses.mask.w,0.)

    def test_constructor_defaults_do_not_enable_additional_supervision(self):
        cfg = clean.base.OmegaConf.create(dict(trainer=dict(losses=dict(mask=dict(w=.05)))))
        with self.assertRaisesRegex(ValueError,'mask supervision'):
            clean.complete_trainer_config(cfg)

    def test_depth_protocol_change_is_rejected(self):
        cfg = clean.base.OmegaConf.create(dict(trainer=dict(losses=dict(depth=dict(w=.1)))))
        with self.assertRaisesRegex(ValueError,'frozen 0.01'):
            clean.complete_trainer_config(cfg)

    def test_legacy_visual_config_gets_road_default(self):
        cfg = fixture()
        cfg.data.pixel_source.pop('load_road_mask',None)
        result = clean.complete_data_config(cfg)
        self.assertIs(result.data.pixel_source.load_road_mask,False)
        self.assertNotIn('load_road_mask',cfg.data.pixel_source)
        self.assertIs(result.data.lidar_source.load_lidar,False)

    def test_existing_optional_values_and_nullable_ranges_preserved(self):
        cfg = fixture()
        cfg.data.pixel_source.load_road_mask = True
        cfg.data.lidar_source.truncated_max_range = None
        result = clean.complete_data_config(cfg)
        self.assertIs(result.data.pixel_source.load_road_mask,True)
        self.assertIsNone(result.data.lidar_source.truncated_max_range)

    def test_missing_essential_fields_reported_together(self):
        cfg = fixture()
        del cfg.data.data_root
        del cfg.data.pixel_source.undistort
        with self.assertRaises(ValueError) as context:
            clean.complete_data_config(cfg)
        self.assertIn('data.data_root',str(context.exception))
        self.assertIn('data.pixel_source.undistort',str(context.exception))

    def test_forbidden_initialization_sources_rejected(self):
        cfg = fixture()
        cfg.data.lidar_source.load_lidar = True
        with self.assertRaisesRegex(ValueError,'forbids LiDAR'):
            clean.complete_data_config(cfg)


if __name__=='__main__':
    unittest.main()
