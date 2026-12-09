#!/usr/bin/env python3
"""Native extension import and optional GPU forward smoke, not a quality metric."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import torch
import diff_lidargs_surfel_rasterization as raster
import chamfer_3D

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/paper_part1_2_runs/bootstrap/extension_probe.json'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-gpu',action='store_true');a=p.parse_args()
    so=next(Path(raster.__file__).parent.glob('_C*.so'))
    result=dict(torch=torch.__version__,cuda_available=torch.cuda.is_available(),
                surfel_path=str(so),surfel_sha256=hashlib.sha256(so.read_bytes()).hexdigest(),
                chamfer_path=chamfer_3D.__file__,
                upstream_settings=list(raster.GaussianRasterizationSettings._fields),
                repository_hfov_api_compatible='hfov' in raster.GaussianRasterizationSettings._fields,
                gpu_forward_executed=False,quality_metrics_measured=False)
    result['compiled_architectures']=subprocess.check_output(
        ['/usr/local/cuda-12.4/bin/cuobjdump','--list-elf',str(so)],text=True).strip().splitlines()
    if torch.cuda.is_available():
        try:
            dev='cuda'; eye=torch.eye(4,device=dev)
            settings=raster.GaussianRasterizationSettings(image_height=16,image_width=128,
                bg=torch.zeros(2,device=dev),scale_modifier=1.,depth_threshold=.001,
                viewmatrix=eye,projmatrix=eye,sh_degree=0,campos=torch.zeros(3,device=dev),
                prefiltered=False,beam_inclinations=torch.linspace(-.2,.2,16,device=dev),
                lidar_far=80,lidar_near=0,debug=False)
            with torch.no_grad():
                outputs=raster.GaussianRasterizer(settings)(
                    means3D=torch.tensor([[5.,0.,0.]],device=dev),means2D=torch.zeros((1,3),device=dev),
                    opacities=torch.ones((1,1),device=dev)*.8,
                    colors_precomp=torch.tensor([[.5,.9]],device=dev),
                    scales=torch.ones((1,2),device=dev)*.2,
                    rotations=torch.tensor([[1.,0.,0.,0.]],device=dev))
                torch.cuda.synchronize()
            result.update(gpu_forward_executed=True,gpu_forward_shapes=[list(x.shape) for x in outputs],
                          gpu_forward_finite=all(bool(torch.isfinite(x).all()) for x in outputs),
                          gpu_name=torch.cuda.get_device_name(0))
        except Exception as exc:
            result['gpu_forward_error']=repr(exc)
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if a.require_gpu and not result.get('gpu_forward_finite',False): raise SystemExit(2)

if __name__=='__main__':main()
