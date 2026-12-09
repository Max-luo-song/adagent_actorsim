import fcntl
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import support as io
from clean_ab import inspect_scene


class SuiteChecks(unittest.TestCase):
    def conditioning_plan(self,root):
        checkpoint=root/'checkpoint.bin';checkpoint.write_bytes(b'synthetic CPU fixture')
        report=root/'report.json'
        io.write(report,dict(recommended_for_data_regeneration='interpolate',quality_checks={'interpolate':{'passed':True}}))
        policy=dict(schema='scene_appearance_conditioning_v1',source_training_frame_policy='direct',
            source_holdout_policy='interpolate',checkpoint=io.asset(checkpoint),validation_report=io.asset(report),
            source_train_frames=[0,2],time_denominator=8)
        path=root/'policy.json';io.write(path,policy)
        return dict(source_checkpoint=io.asset(checkpoint),job={'conditioning':dict(policy=policy,
            policy_asset=io.asset(path),global_lighting_fingerprint='synthetic-light')})

    def test_conditioned_frame_rgb_gradient_and_context_isolation_cpu(self):
        import runtime  # Native import paths; no backend/model construction.
        import task_a
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        import framework, sys
        class Light(torch.nn.Module):
            def __init__(self):
                super().__init__();self.appearance_embedding=torch.nn.Embedding(9,1)
                with torch.no_grad():self.appearance_embedding.weight[:,0]=torch.arange(9)/10
            def forward(self,time,ids):return (self.appearance_embedding(ids)+time).reshape(-1,1,1)
        with tempfile.TemporaryDirectory() as tmp:
            plan=self.conditioning_plan(Path(tmp))
            bindings=(framework.Renderer,sys.modules.get('experiment'))
            w=task_a.conditioning_module(plan);other=task_a.conditioning_module(plan)
            self.assertEqual(bindings,(framework.Renderer,sys.modules.get('experiment')))
            self.assertIsNot(w.CONTEXT,other.CONTEXT)
            w.CONTEXT['global_lighting_fingerprint']='first-instance'
            self.assertEqual(other.CONTEXT['global_lighting_fingerprint'],'synthetic-light')
            self.assertEqual(plan['job']['conditioning']['global_lighting_fingerprint'],'synthetic-light')
            light=Light().requires_grad_(False);color=torch.nn.Parameter(torch.tensor(.5))
            cameras={c:SimpleNamespace(unique_img_idx=torch.arange(3)*3+c) for c in [0,1,2]}
            r=object.__new__(w.ConditionedRenderer);r.backend=SimpleNamespace(cameras_data=cameras)
            r.light=light;r.conditioning=w.CONTEXT['policy'];r.tables=w.build_tables(light,cameras,[0,2],8)
            def frame(instance,pose,frame,cam):
                return dict(image_infos=dict(img_idx=torch.full((8,8),frame,dtype=torch.long),normed_time=torch.tensor([frame/2])))
            def rgb(instance,data,layers=False):
                value=light(torch.tensor([[1/8]]),data['image_infos']['img_idx'].flatten()[:1])
                return {'rgb':color*value.expand(8,8,3)}
            with patch.object(w.BaseRenderer,'frame',frame),patch.object(w.BaseRenderer,'rgb',rgb):
                data=r.frame(np.eye(4),1,1);r.rgb(data)['rgb'].mean().backward()
            audit=data['_appearance_conditioning']
            self.assertEqual(audit['policy_sha256'],plan['job']['conditioning']['policy_asset']['sha256'])
            self.assertEqual(audit['lighting']['source_frames'],[0,2])
            self.assertTrue((data['image_infos']['img_idx']==4).all())
            self.assertGreater(float(color.grad),0)
            self.assertFalse(light._forward_hooks)

    def test_conditioning_context_rejects_changed_policy_and_wrong_parent(self):
        import runtime
        import task_a
        import copy
        with tempfile.TemporaryDirectory() as tmp:
            plan=self.conditioning_plan(Path(tmp))
            changed=copy.deepcopy(plan);changed['job']['conditioning']['policy']['time_denominator']=9
            with self.assertRaisesRegex(ValueError,'Conditioning policy changed'):task_a.conditioning_module(changed)
            changed=copy.deepcopy(plan);changed['source_checkpoint']['sha256']='wrong-parent'
            with self.assertRaisesRegex(ValueError,'another checkpoint'):task_a.conditioning_module(changed)
            Path(plan['job']['conditioning']['policy_asset']['path']).write_text('{}')
            with self.assertRaises(ValueError):task_a.conditioning_module(plan)

    def test_fid_low_rank_matches_covariance_formula(self):
        from runtime import fid_low_rank
        from scipy.linalg import sqrtm
        rng=np.random.default_rng(12);x=rng.normal(size=(36,6));y=rng.normal(size=(36,6))+.2
        expected=((x.mean(0)-y.mean(0))**2).sum()+np.trace(np.cov(x,rowvar=False)+np.cov(y,rowvar=False)-2*sqrtm(np.cov(x,rowvar=False)@np.cov(y,rowvar=False))).real
        self.assertAlmostEqual(fid_low_rank(x,y),expected,places=9)
        self.assertAlmostEqual(fid_low_rank(x,x),0.,places=9)

    def test_scanner_rejects_missing_camera_and_bad_lidar(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'551'
            for d in ['images','lidar','ego_pose','intrinsics','extrinsics']:(p/d).mkdir(parents=True)
            for c in [0,1,2]:
                np.savetxt(p/'intrinsics'/f'{c}.txt',[100.,100.,12.,12.,0,0,0,0,0]);np.savetxt(p/'extrinsics'/f'{c}.txt',np.eye(4))
            for f in range(12):
                pose=np.eye(4);pose[0,3]=f*.1;np.savetxt(p/'ego_pose'/f'{f:03d}.txt',pose)
                for c in [0,1,2]:Image.new('RGB',(24,24)).save(p/'images'/f'{f:03d}_{c}.jpg')
                points=np.zeros((8,14),np.float32);points[:,3]=2.;points.tofile(p/'lidar'/f'{f:03d}.bin')
            self.assertTrue(inspect_scene(p,deep=True)['usable'])
            (p/'images/003_1.jpg').unlink()
            self.assertFalse(inspect_scene(p)['usable'])
            Image.new('RGB',(24,24)).save(p/'images/003_1.jpg')
            (p/'lidar/001.bin').write_bytes(b'x')
            self.assertFalse(inspect_scene(p)['usable'])

    def test_shared_global_locks_and_distinct_gpu_locks_coexist(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with (p/'global').open('a') as a,(p/'global').open('a') as b,(p/'gpu1').open('a') as c,(p/'gpu2').open('a') as d:
                for f in [a,b]:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                for f in [c,d]:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with (p/'gpu1').open('a') as same:
                    with self.assertRaises(BlockingIOError):fcntl.flock(same,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test_protected_directories_rejected_before_writes(self):
        with self.assertRaises(ValueError):io.output(io.OLD)
        with self.assertRaises(ValueError):io.output(io.ROOT/'outputs/v9-cegar-e2e-v1/test')

if __name__=='__main__':unittest.main()
