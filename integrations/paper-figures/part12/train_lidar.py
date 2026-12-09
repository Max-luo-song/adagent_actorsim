"""Run upstream independent LiDAR-GS with a frozen split and real-packet adapter."""
import argparse
from argparse import ArgumentParser
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from .prepare import load_protocols,key,write
from .raw_lidar import RUNS
from .lidar_dataset import NativeAdapter

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--scene',required=True);parser.add_argument('--iterations',type=int,default=10000)
    args=parser.parse_args();item,protocol=load_protocols([args.scene])[0]
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for native LiDAR-GS training')
    out=RUNS/'lidar'/key(protocol);out.mkdir(parents=True,exist_ok=True)
    if (out/'training_completed.json').exists():
        done=json.loads((out/'training_completed.json').read_text())
        if done['protocol_sha256']!=item['sha256'] or done['iterations']!=args.iterations:raise ValueError('Existing completed run has a different protocol/budget')
        print('Completed LiDAR training retained:',out);return
    if list(out.glob('*/0/iteration_*/point_cloud.ply')):
        raise RuntimeError('Unreceipted native LiDAR weights retained; refusing silent retraining/overwrite: '+str(out))
    source=RUNS/'sources/LiDAR-GS';sys.path.insert(0,str(source));os.chdir(source)
    # This hook is scoped to this process. It preserves upstream CUDA kernels.
    from .geometry import settings_360
    import gaussian_renderer
    gaussian_renderer.GaussianRasterizationSettings=settings_360
    from scene import cameras
    native_init=cameras.Camera.__init__;image_cache={};mask_cache={}
    # Native Scene builds repeated camera lists for every object. Share immutable
    # GT tensors to fit 24GB without changing any rendered rays or training labels.
    def shared_init(self,*a,**kw):
        uid=kw['colmap_id'];image=np.asarray(kw['image']);mask=np.asarray(kw['img_mask'])
        token=(uid,image.shape);mask_token=('ones',mask.shape) if np.all(mask==1) else ('frame',uid,mask.shape)
        # Constructor's tensor calls are intercepted only during this synchronous
        # constructor; all other tensors follow the original Torch implementation.
        tensor=torch.tensor
        def shared_tensor(value,*ta,**tk):
            if value is kw['image']:
                if token not in image_cache:image_cache[token]=tensor(value,*ta,**tk)
                return image_cache[token]
            if value is kw['img_mask']:
                if mask_token not in mask_cache:mask_cache[mask_token]=tensor(value,*ta,**tk)
                return mask_cache[mask_token]
            return tensor(value,*ta,**tk)
        torch.tensor=shared_tensor
        try:native_init(self,*a,**kw)
        finally:torch.tensor=tensor
    cameras.Camera.__init__=shared_init
    text=(source/'train.py').read_text()
    begin=text.index('import subprocess\ncmd = ');end=text.index("os.system('echo $CUDA_VISIBLE_DEVICES')",begin)+len("os.system('echo $CUDA_VISIBLE_DEVICES')")
    text=text[:begin]+'# Preserve the caller GPU assignment; no import-time GPU selection.\n'+text[end:]
    if text.count('test_timestamp = [10,20,31,41]')!=1:raise ValueError('Upstream split changed')
    text=text.replace('test_timestamp = [10,20,31,41]','test_timestamp = paper_test_indices')
    text=text.replace('raydrop_loss = mse_loss(render_raydrop,ray_drop)',
        'raydrop_loss = ((render_raydrop-ray_drop).square()*gt_objmask).sum()/gt_objmask.sum().clamp_min(1)')
    text=text.replace('        loss.backward()',"        if not torch.isfinite(loss): raise RuntimeError('Non-finite LiDAR loss at iteration '+str(iteration))\n        loss.backward()")
    namespace={'__name__':'part12_native_lidar_training','__file__':str(source/'train.py'),
               'paper_test_indices':[f-protocol['start_timestep'] for f in protocol['test_frames']]}
    exec(compile(text,str(source/'train.py'),'exec'),namespace)
    torch.set_num_threads(4)
    from arguments import ModelParams,PipelineParams,OptimizationParams
    p=ArgumentParser();lp=ModelParams(p);pp=PipelineParams(p);op=OptimizationParams(p);defaults=p.parse_args([])
    defaults.source_path=str(RUNS/'lidar_data'/key(protocol));defaults.model_path=str(out)
    defaults.iterations=args.iterations;defaults.voxel_size=.15;defaults.max_depth=80
    model=lp.extract(defaults);model.block_id=0;opt=op.extract(defaults);pipe=pp.extract(defaults)
    adapter=NativeAdapter(protocol)
    logger=logging.getLogger('part12_lidar');logger.addHandler(logging.StreamHandler());logger.setLevel(logging.INFO)
    export_folder=out/'native_test_exports';export_folder.mkdir(exist_ok=True)
    checkpoint_reloaded=False
    def export_report(tb,model_args,dataset_name,iteration,views,test_timestamp,models,valid_models,pipe,background,logger):
        # Export all requested test frames with native renderer tensors, not RGB depth.
        with torch.no_grad():
            for view in views:
                frame=int(view.image_name)
                if frame not in protocol['test_frames']:continue
                w2l=np.eye(4);w2l[:3,:3]=view.R.T;w2l[:3,3]=view.T;l2w=np.linalg.inv(w2l)
                valid=[]
                for mid in valid_models[frame]:
                    info=models[mid];tp=info.time_poses[frame];info.gaussians.eval()
                    valid.append(namespace['ValidModeInfo'](model_id=mid,model_pose=l2w@tp.camera_pose,
                        model_view=tp.view,model_gaussians=info.gaussians,need_train=False))
                result=gaussian_renderer.renderComposite(view,background,pipe,valid,model.max_depth,retain_grad=False)
                rgb=result['render'].detach().cpu().numpy();distance=result['depth'].detach().cpu().numpy().squeeze()
                np.savez_compressed(export_folder/f'{frame:06d}.npz',range=distance,
                    intensity=rgb[0],hit_probability=rgb[1],beam_inclinations=adapter.beams,
                    source_frame=frame,renderer='upstream native CUDA surfel',hfov=2*np.pi,
                    checkpoint_reloaded=checkpoint_reloaded)
    namespace['train_composite_report']=export_report
    torch.manual_seed(0);np.random.seed(0)
    import random;random.seed(0)
    started=time.monotonic()
    write(out/'execution_contract.json',dict(protocol_sha256=item['sha256'],iterations=args.iterations,
        source_train_sha256=hashlib.sha256((source/'train.py').read_bytes()).hexdigest(),
        isolated_training_adapter_sha256=hashlib.sha256(text.encode()).hexdigest(),
        test_frames=protocol['test_frames'],seed_frames=protocol['train_frames'],camera_depth_used=False,
        hfov_radians=2*np.pi,ray_grid=adapter.packets[0].get('ray_grid','native first-return range image').item() if isinstance(adapter.packets[0].get('ray_grid'),np.ndarray) else 'native first-return range image',
        ray_drop_negative_supervision=protocol['dataset']=='Waymo',gpu_selection_overridden=False))
    namespace['training'](adapter,model,opt,pipe,key(protocol),[args.iterations],[args.iterations],[],None,-1,logger)
    missing=[f for f in protocol['test_frames'] if not (export_folder/f'{f:06d}.npz').is_file()]
    if missing:raise RuntimeError('Missing native test exports: '+str(missing))
    for model_id in [0]+adapter.get_dynamic_obj_id_list():
        for name in ('point_cloud.ply','checkpoints.pth'):
            path=out/str(model_id)/'0'/f'iteration_{args.iterations}'/name
            if not path.is_file():raise FileNotFoundError('Native model save missing: '+str(path))
    # Discard trained-model objects, load saved native PLY/MLP files, and render
    # the held-out rays again. Training exports are never the final evaluation.
    import gc;gc.collect();torch.cuda.empty_cache()
    models={};all_views=None
    for mid in [0]+adapter.get_dynamic_obj_id_list():
        gs=namespace['GaussianModel'](model.feat_dim,model.n_offsets,model.voxel_size,model.update_depth,
            model.update_init_factor,model.update_hierachy_factor,model.use_feat_bank,model.appearance_dim,
            model.ratio,model.add_opacity_dist,model.add_cov_dist,model.add_color_dist,model.color_channel)
        scene=namespace['Scene'](model,mid,adapter,gs,load_iteration=args.iterations,shuffle=False)
        gs.eval();poses={}
        for view in scene.getTotalCameras():
            pose=np.eye(4);pose[:3,:3]=view.R.T;pose[:3,3]=view.T
            poses[int(view.image_name)]=namespace['TimePose'](camera_pose=pose,view=view,valid_mask=view.img_mask,gt_mask=view.original_image)
        models[mid]=namespace['GaussianView'](gaussians=gs,scene=scene,time_poses=poses)
        if mid==0:all_views=scene.getTotalCameras()
    valid={int(view.image_name):[mid for mid in models if int(view.image_name) in models[mid].time_poses] for view in all_views}
    checkpoint_reloaded=True
    export_report(None,model,key(protocol),args.iterations,all_views,protocol['test_frames'],models,valid,
                  pipe,torch.zeros(3,device='cuda'),logger)
    write(out/'training_completed.json',dict(protocol_sha256=item['sha256'],iterations=args.iterations,
        seconds=time.monotonic()-started,gpu=torch.cuda.get_device_name(0),test_exports=len(protocol['test_frames']),
        independent_checkpoint_reload=True))

if __name__=='__main__':main()
