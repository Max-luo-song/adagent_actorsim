"""Native SH HUGSIM training; explicit shared-input baseline variant is required."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import torch
from torch import nn
from .raw_lidar import ROOT,RUNS
from .prepare import load_protocols,key,write

def metric():
    spec=importlib.util.spec_from_file_location('paper_lpips',ROOT/'integrations/sensor-render-smoke/metrics.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    weights=ROOT/'outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4/lpips_metric_only.pth'
    loaded=module.CheckpointLPIPS(weights)
    class Metric(nn.Module):
        def __init__(self):super().__init__();self.network=loaded.model
        def forward(self,x,y):return self.network(x,y,normalize=True).mean()
    return Metric()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',required=True)
    p.add_argument('--accept-shared-data-baseline',action='store_true')
    a=p.parse_args()
    if not a.accept_shared_data_baseline:
        raise ValueError('This bridge uses TRAIN-only measured LiDAR initialization and coarse road/sky priors (semantic CE disabled). It is a native-SH controlled-data baseline, not original InverseForm/UniDepth preprocessing. Explicit --accept-shared-data-baseline required.')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for HUGSIM training')
    item,protocol=load_protocols([a.scene])[0];source=RUNS/'sources/native_hugsim';data=RUNS/'hugsim_data'/key(protocol)
    for f in ('meta_data.json','points3d.ply','ground_points3d.ply','ground_param.pkl'):
        if not (data/f).is_file():raise FileNotFoundError(str(data/f))
    out=RUNS/'hugsim'/key(protocol);out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(source));os.chdir(source)
    from omegaconf import OmegaConf
    from .config import hugsim_config
    cfg=hugsim_config(protocol)
    OmegaConf.save(cfg,out/'controlled_data_config.yaml')
    paper_metric=metric()
    for stage,filename,expected in [('ground','train_ground.py',out/'ckpts/ground_chkpnt30000.pth'),
                                    ('scene','train.py',out/'ckpts/chkpnt30000.pth')]:
        marker=out/(stage+'.completed.json')
        if marker.is_file():
            receipt=json.loads(marker.read_text())
            if receipt['protocol_sha256']!=item['sha256'] or not expected.is_file() or hashlib.sha256(expected.read_bytes()).hexdigest()!=receipt['checkpoint_sha256']:
                raise ValueError('Existing completed stage changed: '+str(marker))
            continue
        pattern='ground_chkpnt*.pth' if stage=='ground' else 'chkpnt*.pth'
        if list((out/'ckpts').glob(pattern)):raise RuntimeError('Unreceipted learned checkpoint retained; no restart/overwrite: '+str(out/'ckpts'))
        original=(source/filename).read_text();old="LearnedPerceptualImagePatchSimilarity().to('cuda')"
        if original.count(old)!=1:raise ValueError('Native LPIPS construction changed')
        code=original.replace(old,"paper_lpips.to('cuda')")
        if stage=='ground':
            old_std='distort_3d_loss += torch.std(ys)'
            new_std='distort_3d_loss += (torch.sqrt(torch.var(ys, correction=1) + 1e-12) if ys.numel() > 1 else ys.sum() * 0.0)'
            if code.count(old_std)!=1:raise ValueError('Native distort_3d_loss std line changed')
            code=code.replace(old_std,new_std)
        if stage=='scene':
            old_slice='                ys_gd = c_points_gd[mask_gd, 1]\n                distort_3d_loss += torch.mean((ys - torch.mean(ys_gd))**2)'
            new_slice='                ys_gd = c_points_gd[mask_gd, 1]\n                if ys_gd.numel() > 0:\n                    distort_3d_loss += torch.mean((ys - torch.mean(ys_gd))**2)'
            if code.count(old_slice)!=1:raise ValueError('Native scene distort_3d_loss slice block changed')
            code=code.replace(old_slice,new_slice)
        code=code.replace('        loss.backward()',"        if not torch.isfinite(loss): raise RuntimeError('Non-finite native training loss at iteration '+str(iteration))\n        loss.backward()")
        namespace={'__name__':'paper_native_hugsim','__file__':str(source/filename),'paper_lpips':paper_metric}
        exec(compile(code,str(source/filename),'exec'),namespace)
        torch.manual_seed(0)
        import numpy as np,random
        np.random.seed(0);random.seed(0);started=time.monotonic()
        namespace['training'](cfg)
        if not expected.is_file():raise RuntimeError('Native final checkpoint missing: '+str(expected))
        write(marker,dict(protocol_sha256=item['sha256'],seconds=time.monotonic()-started,
            checkpoint=str(expected),checkpoint_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
            initialization='TRAIN-only shared LiDAR; RGB/road losses; no PBR/SMPL/DiFix',semantic_ce=False,
            native_training_source_sha256=hashlib.sha256(original.encode()).hexdigest(),
            metric_only_adapter='offline strict LPIPS weights, RGB normalize=True',gpu=torch.cuda.get_device_name(0)))
    # Separate checkpoint reload and rerender: never reuse training RGB exports.
    receipt=out/'rerender_completed.json'
    if receipt.is_file():
        saved=json.loads(receipt.read_text())
        if saved['protocol_sha256']!=item['sha256']:raise ValueError('Rerender protocol mismatch')
        return
    import gc;gc.collect();torch.cuda.empty_cache()
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from utils.dynamic_utils import unicycle
    import torchvision
    for target,checkpoint in [('scene.pth','chkpnt30000.pth')]+[(f'dynamic_{track}.pth',f'dynamic_{track}_chkpnt30000.pth') for track in json.loads((data/'meta_data.json').read_text())['verts']]:
        path=out/target
        if not path.exists():path.symlink_to(Path('ckpts')/checkpoint)
    gaussians=GaussianModel(cfg.model.sh_degree,feat_mutable=True,affine=cfg.affine)
    scene=Scene(cfg,gaussians,load_iteration=30000,data_type=cfg.data_type)
    unicycles={}
    for path in (out/'ckpts').glob('unicycle_*.pth'):
        track=path.stem[len('unicycle_'):];unicycles[track]={'model':unicycle.restore(torch.load(path,map_location='cuda'))}
    rerender=out/'rerender_test';rerender.mkdir(exist_ok=True);count=0;started=time.monotonic()
    with torch.inference_mode():
        for camera in scene.getTestCameras():
            image=render(camera,None,gaussians,scene.dynamic_gaussians,unicycles,torch.zeros(3,device='cuda'))['render'].clamp(0,1)
            torchvision.utils.save_image(image,rerender/(camera.image_name+'.png'));count+=1
    if count!=len(protocol['test_samples']):raise RuntimeError('Rerender test count mismatch')
    write(receipt,dict(protocol_sha256=item['sha256'],checkpoint_reloaded=True,test_views=count,seconds=time.monotonic()-started,
          checkpoint=str(out/'ckpts/chkpnt30000.pth')))

if __name__=='__main__':main()
