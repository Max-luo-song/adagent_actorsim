import math
import unittest
import numpy as np
from .geometry import directions,project,require_full_circle,settings_360,native_car_transform,native_car_vertices

class FullCircleContract(unittest.TestCase):
    def test_native_template_bottom_anchor(self):
        source=np.eye(4);source[:3,3]=[10,0,1];size=np.array([4,2,2])
        pose=native_car_transform(source,size);v=native_car_vertices(size)
        points=v@pose[:3,:3].T+pose[:3,3]
        np.testing.assert_allclose(points.min(0),[8,-1,0],atol=1e-12)
        np.testing.assert_allclose(points.max(0),[12,1,2],atol=1e-12)
        np.testing.assert_allclose(pose[:3,3],[10,0,0],atol=1e-12)
    def test_cardinal_directions_and_seam(self):
        xyz=np.array([[1.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[-1.,0.,0.]])
        _,u=project(xyz,[-.1,0,.1],2048)
        np.testing.assert_allclose(u,[1024,512,1536,0],atol=1e-12)

    def test_ray_centers_round_trip(self):
        rng=np.random.default_rng(7);beams=np.linspace(-.4,.2,64)
        for width in (1200,2048,2650):
            ray=directions(beams,width)
            row=rng.integers(0,64,4096);col=rng.integers(0,width,4096)
            rr,cc=project(ray[row,col],beams,width)
            np.testing.assert_array_equal(rr,row)
            error=np.minimum(abs(cc-col),width-abs(cc-col))
            self.assertLess(float(error.max()),2e-12)
            yaw=math.pi-col*2*math.pi/width
            analytic=np.c_[np.cos(beams[::-1][row])*np.cos(yaw),np.cos(beams[::-1][row])*np.sin(yaw),np.sin(beams[::-1][row])]
            np.testing.assert_array_equal(ray[row,col],analytic)

    def test_nonfull_sensor_rejected(self):
        for value in (math.radians(120),360,0,float('nan')):
            with self.assertRaises(ValueError):require_full_circle(value)

    def test_waymo_half_pixel_and_extrinsic_yaw(self):
        width=2650;u=np.arange(width);yaw=.137
        # Independently express the official raw range-image azimuth formula.
        raw_az=(width-u-.5)/width*(2*math.pi)-math.pi-yaw
        raw=np.c_[np.cos(raw_az),np.sin(raw_az),np.zeros(width)]
        virtual=directions([-.1,0,.1],width)[1]
        offset=-math.pi/width-yaw
        rotation=np.array([[math.cos(offset),-math.sin(offset),0],[math.sin(offset),math.cos(offset),0],[0,0,1]])
        np.testing.assert_allclose(virtual@rotation.T,raw,rtol=0,atol=1.5e-15)

    def test_compatibility_is_only_redundant_parameter_removal(self):
        kwargs=dict(image_height=32,image_width=2048,bg=None,scale_modifier=1.,depth_threshold=.001,
            viewmatrix=None,projmatrix=None,sh_degree=0,campos=None,prefiltered=False,
            beam_inclinations=None,lidar_far=80,lidar_near=0,debug=False)
        result=settings_360(hfov=2*math.pi,**kwargs)
        self.assertEqual(result._asdict(),kwargs)
        with self.assertRaises(ValueError):settings_360(hfov=math.radians(120),**kwargs)

if __name__=='__main__':unittest.main()
