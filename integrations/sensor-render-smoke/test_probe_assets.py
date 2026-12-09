"""CPU fixtures only; no renderer allocation or experiment model weights."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from probe_assets import prepare_scene_spec

class ProbeAssets(unittest.TestCase):
    def fixture(self,root):
        data=root/'native';hashes={}
        for folder in ['intrinsics','extrinsics']:
            (data/folder).mkdir(parents=True)
            for i in [0,1,2]:
                path=data/folder/f'{i}.txt'
                np.savetxt(path,np.eye(4) if folder=='extrinsics' else np.array([100,100,50,50,0,0,0,0,0]))
                hashes[f'{folder}/{i}.txt']=hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint=root/'fixture_checkpoint';checkpoint.write_text('CPU file-existence fixture, never loaded')
        config=root/'config.yaml';config.write_text('{}')
        vehicle=root/'vehicle.json';vehicle.write_text('{}')
        source=root/'source.json';source.write_text(json.dumps(dict(scene=551,data_dir=str(data),inputs=str(root/'nonexistent_relocated_code'),
            camera_ids=[0,1,2],frames=1,pose_fps_assumption=10.,checkpoint=str(checkpoint),source_config=str(config),metadata_sha256=hashes)))
        manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(schema='unified_scene_v1',backend='hugsim_geometry_sr_pbr_v1',
            source_report=str(source),fps=10.,fps_authority='source_metadata_assumption',render_scale=1.,vehicle_config=str(vehicle),
            camera_order=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT'])))
        return manifest,source,data
    def test_full_scene_preflight_uses_verified_data_and_preserves_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,source,data=self.fixture(root)
            before=(manifest.read_bytes(),source.read_bytes())
            spec,receipt=prepare_scene_spec(manifest,root/'out')
            self.assertEqual(spec.source['inputs'],str(data));self.assertEqual(len(receipt['calibration_files']),6)
            self.assertTrue(receipt['scene_preflight_passed']);self.assertFalse(receipt['archived_inputs_modified'])
            self.assertEqual(before,(manifest.read_bytes(),source.read_bytes()))
            self.assertFalse((root/'nonexistent_relocated_code').exists())
            prepare_scene_spec(manifest,root/'out')
    def test_mismatched_calibration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,source,data=self.fixture(root)
            (data/'intrinsics/0.txt').write_text('changed')
            with self.assertRaisesRegex(ValueError,'differs from source report'):prepare_scene_spec(manifest,root/'out')
    def test_missing_calibration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest,source,data=self.fixture(root)
            (data/'extrinsics/0.txt').rename(data/'extrinsics/0.missing')
            with self.assertRaisesRegex(FileNotFoundError,'Missing native calibrations'):prepare_scene_spec(manifest,root/'out')

if __name__=='__main__':unittest.main()
