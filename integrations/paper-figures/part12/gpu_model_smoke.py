"""Small synthetic constructor/render/backward check before native long training."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
from .raw_lidar import RUNS
from .prepare import write

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--module',choices=['hugsim','lidar'],required=True);a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.manual_seed(0);rng=np.random.default_rng(0)
    source=RUNS/'sources'/('native_hugsim' if a.module=='hugsim' else 'LiDAR-GS');sys.path.insert(0,str(source))
    from scene.gaussian_model import GaussianModel
    from utils.graphics_utils import BasicPointCloud
    from scene.cameras import Camera
    import gaussian_renderer
    xyz=rng.uniform(-1,1,(256,3)).astype(np.float32)
    if a.module=='hugsim':
        xyz[:,2]+=6
        model=GaussianModel(3,affine=True)
        model.create_from_pcd(BasicPointCloud(xyz,np.full_like(xyz,.4),np.zeros_like(xyz)),1.)
        camera=Camera(width=128,height=64,image=np.zeros((64,128,3),np.float32),
            K=np.array([[100.,0,64],[0,100,32],[0,0,1]]),c2w=np.eye(4),image_name='smoke',data_device='cpu')
        result=gaussian_renderer.render(camera,None,model,{}, {},torch.zeros(3,device='cuda'))
    else:
        xyz[:,0]+=6
        model=GaussianModel(feat_dim=32,n_offsets=6,voxel_size=.1,appearance_dim=0,color_channel=2)
        model.set_appearance(1)
        model.create_from_pcd(BasicPointCloud(xyz,np.zeros_like(xyz),np.zeros_like(xyz)),1.)
        camera=Camera(colmap_id=0,R=np.eye(3),T=np.zeros(3),FoVx=2,FoVy=2,image=np.zeros((3,16,128),np.float32),
            gt_alpha_mask=None,img_mask=np.ones((16,128),np.float32),image_name=0,uid=0,
            beam_inclinations=np.linspace(-.3,.3,16),lidar_center=np.zeros((1,3),np.float32),
            original_lidar_center=np.zeros((1,3),np.float32),data_device='cuda')
        model.eval()
        result=gaussian_renderer.render(camera,torch.zeros(3,device='cuda'),SimpleNamespace(**{'convert_SHs_python': False, 'compute_cov3D_python': False, 'debug': False}),model,80,retain_grad=True)
    tensor=result['render']
    if not torch.isfinite(tensor).all():raise RuntimeError('Non-finite native render')
    tensor.mean().backward();torch.cuda.synchronize()
    # A real backward pass must reach at least one learned tensor.
    params=[v for v in vars(model).values() if isinstance(v,torch.Tensor) and v.requires_grad]
    grads=[p.grad for p in params if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):raise RuntimeError('Native gradient check failed')
    result=dict(module=a.module,gpu=torch.cuda.get_device_name(0),synthetic=True,quality_metrics_measured=False,
                native_model_constructed=True,render_shape=list(tensor.shape),render_finite=True,
                backward_finite=True,gradient_tensors=len(grads))
    write(RUNS/'bootstrap'/f'{a.module}_native_gpu_smoke.json',result);print(result)

if __name__=='__main__':main()
