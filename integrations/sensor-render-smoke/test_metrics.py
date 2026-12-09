import copy
import unittest
import numpy as np
from metrics import image_metrics,alignment,sync_checks

class Metrics(unittest.TestCase):
    def test_identity_and_known_psnr(self):
        a=np.zeros((32,32,3),np.uint8)
        r=image_metrics(a,a)
        self.assertTrue(r['psnr_infinite']);self.assertIsNone(r['psnr_db']);self.assertEqual(r['ssim'],1.)
        b=np.full_like(a,51)
        self.assertAlmostEqual(image_metrics(a,b)['psnr_db'],-20*np.log10(.2),places=5)
        with self.assertRaises(ValueError):image_metrics(a,b[:16])
    def test_independent_projection_residual_and_empty_visibility(self):
        p=np.array([[0.,0.,10.],[1.,0.,10.],[0,0,-10]])
        k=np.array([[10.,0,2],[0,10,2],[0,0,1]])
        depth=np.full((5,5),10.);alpha=np.ones_like(depth)
        r,uv,d=alignment(p,np.eye(4),np.eye(4),k,depth,alpha)
        self.assertEqual(r['projected_points'],2);self.assertEqual(r['camera_z_mae_m'],0.)
        world=np.eye(4);world[2,3]=1
        r,_,_=alignment(p,world,np.eye(4),k,depth,alpha)
        self.assertAlmostEqual(r['camera_z_mae_m'],1.)
        r,_,_=alignment(p,np.eye(4),np.eye(4),k,depth,alpha*0)
        self.assertEqual(r['projected_points'],0);self.assertIsNone(r['camera_z_mae_m'])
    def test_sync_catches_mount_clock_revision_and_consumer_leak(self):
        context=dict(source_frame=10,source_timestamp_s=1.,revision=1)
        receipt=dict(source_frame=10,source_timestamp_s=1.,revision=1,sensor_to_ego=np.eye(4).tolist(),sensor_to_world=np.eye(4).tolist(),feeds_UniAD=False,feeds_controller=False,shared_actor_tensors={'RigidNodes':True})
        data=dict(sensor_to_world=np.eye(4),source_frame=np.array(10),source_timestamp_s=np.array(1.))
        self.assertTrue(sync_checks(context,receipt,data,np.eye(4))['passed'])
        for key,value in [('source_timestamp_s',1.1),('revision',0),('feeds_UniAD',True)]:
            r=copy.deepcopy(receipt);r[key]=value
            self.assertFalse(sync_checks(context,r,data,np.eye(4))['passed'])
        r=copy.deepcopy(receipt);r['sensor_to_world'][0][3]=.5
        self.assertFalse(sync_checks(context,r,data,np.eye(4))['passed'])

if __name__=='__main__':unittest.main()
