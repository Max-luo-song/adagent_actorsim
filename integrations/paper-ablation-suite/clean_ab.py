"""Multi-scene compatibility entry, leaving the frozen original clean_ab intact."""
import argparse
import gc
import math
import os
from pathlib import Path
from unittest.mock import patch
import support as io


def inspect_scene(path,deep=False):
    import numpy as np
    from PIL import Image
    path=Path(path);problems=[]
    # This adapter uses Waymo axes/calibration. Do not silently interpret
    # nuScenes or other processed datasets as Waymo because they have LiDAR.
    if any('nuscenes' in part.lower() or 'pandaset' in part.lower() or 'qcraft' in part.lower() for part in path.parts):
        return dict(scene=int(path.name),data_dir=str(path.resolve()),num_frames=0,usable=False,reasons=['non-Waymo layout requires a separate calibration adapter'])
    poses=sorted((path/'ego_pose').glob('*.txt'))
    ids=sorted(int(p.stem) for p in poses if p.stem.isdigit())
    n=len(ids)
    if n<12 or ids!=list(range(n)):problems.append('ego_pose must be contiguous 0..N-1, N>=12')
    if n<12:return dict(scene=int(path.name),data_dir=str(path.resolve()),num_frames=n,usable=False,reasons=problems)
    missing=[]
    for c in [0,1,2]:
        for group,count in [('intrinsics',9),('extrinsics',16)]:
            p=path/group/f'{c}.txt'
            if not p.is_file():missing.append(str(p));continue
            try:
                value=np.loadtxt(p)
                if value.size!=count or not np.isfinite(value).all():problems.append(str(p)+': invalid calibration')
                if group=='intrinsics' and (value.reshape(-1)[:2]<=0).any():problems.append(str(p)+': nonpositive focal length')
            except Exception as exc:problems.append(str(p)+': '+str(exc))
    image_names={p.name for p in (path/'images').iterdir()} if (path/'images').is_dir() else set()
    lidar_names={p.name for p in (path/'lidar').iterdir()} if (path/'lidar').is_dir() else set()
    for f in ids:
        missing += [str(path/'images'/f'{f:03d}_{c}.jpg') for c in [0,1,2] if f'{f:03d}_{c}.jpg' not in image_names]
        if f'{f:03d}.bin' not in lidar_names:missing.append(str(path/'lidar'/f'{f:03d}.bin'))
    sampled=ids if deep else sorted(set([0,1,n//2,n-1])&set(ids))
    for f in sampled:
        try:
            pose=np.loadtxt(path/'ego_pose'/f'{f:03d}.txt')
            if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1]):problems.append(f'Invalid pose {f}')
            if not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-3):problems.append(f'Invalid pose rotation {f}')
        except Exception as exc:problems.append(f'Pose {f}: {exc}')
        for c in [0,1,2]:
            p=path/'images'/f'{f:03d}_{c}.jpg'
            if not p.is_file():missing.append(str(p));continue
            try:
                with Image.open(p) as im:im.verify()
            except Exception as exc:problems.append(str(p)+': '+str(exc))
        p=path/'lidar'/f'{f:03d}.bin'
        if not p.is_file():missing.append(str(p));continue
        if p.stat().st_size==0 or p.stat().st_size%56:problems.append(str(p)+': not float32 Nx14 Waymo LiDAR');continue
        points=np.memmap(p,dtype=np.float32,mode='r').reshape(-1,14)
        probe=points if deep else np.concatenate([points[:512],points[-512:]])
        if not np.isfinite(probe[:,0:6]).all():problems.append(str(p)+': nonfinite LiDAR')
        if not np.isin(probe[:,13],np.arange(5)).all() or not np.isin(probe[:,9],np.arange(-1,5)).all():problems.append(str(p)+': non-Waymo Nx14 laser/flow column schema')
        if deep and f and not ((points[:,9]==0)&(points[:,3]>-2)&(points[:,3]<80)).any():problems.append(str(p)+': no label-0 background in frozen ego-x crop')
    if missing:problems.append(f'Missing {len(missing)} required files: '+repr(missing[:15]))
    return dict(scene=int(path.name),data_dir=str(path.resolve()),num_frames=n,usable=not problems,reasons=problems,
        validation='all required file names + sampled content' if not deep else 'all required files and all contents')


def discover(external):
    candidates=[]
    ignored={'.git','.pixi','.cache','site-packages','node_modules','__pycache__','v9-cegar-e2e-v1','runtime_env'}
    for directory,dirs,files in os.walk(external,followlinks=False):
        dirs[:]=[d for d in dirs if d not in ignored and not d.startswith('.') and not d.startswith('autonomous-patch') and 'nuscenes' not in d.lower()]
        p=Path(directory)
        if p.name.isdigit() and 'images' in dirs and 'lidar' in dirs:
            candidates.append(p);dirs[:]=[]
        else:
            # None of these leaf stores can contain a supported scene root
            # (which must itself have sibling images/lidar/ego_pose folders).
            dirs[:]=[d for d in dirs if d not in {'images','lidar','frames','sky_masks','dynamic_masks','road_masks','humanpose','ego_pose','checkpoints','weights','checkpoints_all'}]
    # Repeated symbolic views of the same dataset are counted once.
    unique={str(p.resolve()):p for p in candidates}
    print('Discovered',len(unique),'numeric multimodal candidate directories; checking schema/completeness',flush=True)
    def priority(p):
        canonical=io.EXTERNAL/'adscenegraph/data/waymo/processed/training'
        return (int(p.name),0 if p.parent==canonical else 1,str(p))
    result=[];admitted=set();used_ids=set()
    cache=io.ROOT/'outputs/paper_ablation_suite/discovery_cache';cache.mkdir(parents=True,exist_ok=True)
    import hashlib
    for index,p in enumerate(sorted(unique.values(),key=priority)):
        stamp={name:(p/name).stat().st_mtime_ns if (p/name).exists() else None for name in ['images','lidar','ego_pose','intrinsics','extrinsics']}
        cache_file=cache/(hashlib.sha256(str(p.resolve()).encode()).hexdigest()+'.json')
        cached=io.read(cache_file) if cache_file.exists() else None
        if cached and cached.get('directory_stamp')==stamp:record=cached['record']
        else:
            try:record=inspect_scene(p)
            except Exception as exc:record=dict(scene=int(p.name),data_dir=str(p.resolve()),num_frames=None,usable=False,reasons=[type(exc).__name__+': '+str(exc)])
            io.write(cache_file,dict(directory_stamp=stamp,record=record))
        result.append(record)
        if index%25==0:print('Scan',index+1,'/',len(unique),'accepted unique sequences:',len(admitted),flush=True)
        if record['usable']:
            n=record['num_frames']
            signature=hashlib.sha256(b''.join((p/f).read_bytes() for f in ['ego_pose/000.txt',f'ego_pose/{n-1:03d}.txt','intrinsics/0.txt','extrinsics/0.txt'])+str(n).encode()).hexdigest()
            record['sequence_signature']=signature
            if signature in admitted:record.update(usable=False,reasons=['duplicate trajectory/calibration sequence fingerprint'])
            else:
                record['sequence_key']=f'{int(p.name):03d}'+('-'+signature[:8] if int(p.name) in used_ids else '')
                admitted.add(signature);used_ids.add(int(p.name))
    return result


def prepare(scene,data,out):
    import runtime as rt
    np=rt.np
    info=inspect_scene(data,deep=True)
    if info['scene']!=scene or not info['usable']:raise ValueError(info)
    n=info['num_frames'];test=list(range(10,n,10));train=[f for f in range(1,n) if f not in test]
    cfg=rt.base.OmegaConf.load(io.OLD/'clean_config.yaml')
    view=out/'data_view';view.mkdir(exist_ok=True);link=view/f'{scene:03d}'
    if link.exists():
        if link.resolve()!=Path(data).resolve():raise ValueError('Existing data alias differs')
    else:link.symlink_to(Path(data).resolve(),target_is_directory=True)
    cfg.data.data_root=str(view);cfg.data.scene_idx=scene;cfg.data.start_timestep=0;cfg.data.end_timestep=-1
    cfg=rt.clean.complete_trainer_config(rt.clean.complete_data_config(cfg))
    config=out/'clean_config.yaml'
    if config.exists():
        if rt.base.OmegaConf.to_container(rt.base.OmegaConf.load(config))!=rt.base.OmegaConf.to_container(cfg):raise ValueError('Changed config')
    else:rt.base.OmegaConf.save(cfg,config)
    centres=np.stack([rt.study.ego_pose(str(data),f)[:3,3] for f in train])
    lo=centres.min(0)-np.array([40.,40.,5.]);hi=centres.max(0)+np.array([40.,40.,20.])
    rng=np.random.default_rng(20261124)
    xyz=rng.uniform(lo,hi,(30000,3)).astype(np.float32);colors=rng.uniform(.3,.7,(30000,3)).astype(np.float32)
    seed=out/'random_seed.npz'
    if seed.exists():
        z=np.load(seed)
        if not np.array_equal(z['xyz'],xyz) or not np.array_equal(z['colors'],colors):raise ValueError('Changed seed')
    else:np.savez_compressed(seed,xyz=xyz,colors=colors,aabb=np.stack([lo,hi]).astype(np.float32))
    order=np.random.default_rng(0).permutation(train).tolist()
    samples=([[f,c] for f in order for c in [0,1,2]]*math.ceil(300/(3*len(order))))[:300]
    reference=io.read(io.OLD/'short/protocol.json')
    plan=dict(reference,num_frames=n,scene=scene,short_steps=300,train_frames=train,test_frames=test,
        training_samples=samples,test_samples=[[f,c] for f in test for c in [0,1,2]],novel_samples=[],
        parent_checkpoint=str(out/'initialization/checkpoint_final.pth'),seed_file=str(seed),
        source=dict(scene=scene,start_timestep=0,data_dir=str(Path(data).resolve()),source_config=str(config)),
        metric_checkpoint=str(io.OLD/'lpips_metric_only.pth'),manifest=None,
        prior_diagnostic_test_frames=[],interpretation='Shared zero-history random static SH; RGB-only vs RGB+0.01 real-LiDAR depth; 300 identical updates; equal-scene-weight aggregate',
        pins=io.pins()+[io.asset(config),io.asset(seed),io.asset(io.OLD/'lpips_metric_only.pth')])
    files=[p for group in ['intrinsics','extrinsics','ego_pose','images','lidar'] for p in (Path(data)/group).iterdir() if p.is_file()]
    plan['pins'] += [io.asset(p) for p in sorted(files)]
    # Bind reused source modules instead of silently trusting future revisions.
    plan['pins'] += [io.asset(Path(rt.clean.__file__)),io.asset(Path(rt.study.__file__)),io.asset(Path(rt.base.__file__))]
    io.freeze(out/'protocol.json',plan)
    from datasets.driving_dataset_novel_view import DrivingDatasetNovelView
    cpu_cfg=rt.base.OmegaConf.create(rt.base.OmegaConf.to_container(cfg));cpu_cfg.data.preload_device='cpu';cpu_cfg.data.end_timestep=1
    def denied(*args,**kwargs):raise RuntimeError('A clean loader attempted LiDAR')
    with patch.object(rt.base.WaymoLiDARSource,'__init__',denied):
        ds=DrivingDatasetNovelView(cpu_cfg.data);cams=ds.load_specified_cameras([0,1,2],[2,2,2])
        assert ds.lidar_source is None and len(cams)==3
    io.write(out/'preflight.json',dict(passed=True,scene=scene,num_frames=n,train_frames=len(train),test_views=len(test)*3,
        lidar_constructor_blocked=True,source_scene_weights_loaded=False,initialization_points=30000,
        repeated_training_frames=len(set(f for f,c in samples))<100,clock='frame/(N-1), source times preserved',gpu_executed=False))
    return plan


def summary(out,plan):
    import numpy as np
    result={}
    for arm in ['A','B']:
        receipt=io.read(out/'evaluation'/arm/'receipt.json')
        for p in receipt['files']+[receipt['checkpoint']]:io.verify(p)
        rows=io.read(out/'evaluation'/arm/'metrics.json')
        if [(r['frame'],r['camera']) for r in rows]!=[tuple(x) for x in plan['test_samples']]:raise ValueError('Incomplete test set')
        errors=[]
        for f,c in plan['test_samples']:
            with np.load(out/'evaluation'/arm/f'{f:03d}_{c}/geometry.npz') as z:errors.append(z['error'].astype(np.float64))
        e=np.concatenate(errors)
        result[arm]=dict(psnr=float(np.mean([r['psnr_db'] for r in rows])),ssim=float(np.mean([r['ssim'] for r in rows])),
            lpips=float(np.mean([r['lpips'] for r in rows])),depth_mae=float(np.abs(e).mean()),
            depth_rmse=float(np.sqrt((e*e).mean())),depth_p95=float(np.percentile(np.abs(e),95)))
    a,b=[io.read(out/'short'/arm/'receipt.json') for arm in ['A','B']]
    if a['initial_tensor_sha256']!=b['initial_tensor_sha256'] or a['steps']!=300 or b['steps']!=300:raise ValueError('Unmatched paired training')
    if a['selected_tensor_sha256']==b['selected_tensor_sha256']:raise ValueError('No actual A/B tensor difference')
    io.write(out/'summary.json',dict(completed=True,scene=plan['scene'],sequence_key=out.name,data_dir=plan['source']['data_dir'],num_frames=plan['num_frames'],arms=result,
        delta_B_minus_A={k:result['B'][k]-result['A'][k] for k in result['A']},source_scene_weight_history=False,
        online_pointcloud=False,decision_model_invoked=False,geometry_reference='real recorded LiDAR',
        scope='undertrained static SH same-scene control, not converged full-platform quality'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','initialize','train','evaluate','all'])
    p.add_argument('--scene',type=int,required=True);p.add_argument('--data',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args();out=io.output(a.output)
    data=a.data or io.EXTERNAL/'adscenegraph/data/waymo/processed/training'/f'{a.scene:03d}'
    if a.stage in ['prepare','all'] or not (out/'protocol.json').exists():plan=prepare(a.scene,data,out)
    else:plan=io.read(out/'protocol.json')
    if a.dry_run or a.stage=='prepare':print(json_summary(plan));return
    import runtime as rt
    for pin in plan['pins']:io.verify(pin)
    rt.configure_clean(plan)
    with io.gpu():
        init=out/'initialization/receipt.json'
        if a.stage in ['initialize','all']:
            if init.exists():io.verify(io.read(init)['checkpoint'])
            else:
                folder=init.parent;folder.mkdir(exist_ok=False);rt.torch.manual_seed(0)
                backend,owner,_,align=rt.clean_factory(plan,fresh=True)
                try:
                    backend.trainer.save_checkpoint(str(folder),save_only_model=True,is_final=True)
                    backend.trainer.resume_from_checkpoint(plan['parent_checkpoint'],load_only_model=True)
                    io.write(init,dict(checkpoint=io.asset(plan['parent_checkpoint']),no_scene_weight_history=True,lidar_loader_constructed=False,native_reload=True))
                finally:backend.close()
        if a.stage in ['train','evaluate','all']:
            io.verify(io.read(init)['checkpoint'])
            for arm in ['A','B']:
                rt.torch.manual_seed(0);rt.np.random.seed(0)
                if a.stage in ['train','all']:
                    def denied(*args,**kwargs):raise RuntimeError('A LiDAR constructor isolation violated')
                    from contextlib import nullcontext
                    guard=patch.object(rt.base.WaymoLiDARSource,'__init__',denied) if arm=='A' else nullcontext()
                    with guard:rt.study.train_arm(out,plan,'short',arm)
                if a.stage in ['evaluate','all']:rt.study.evaluate_arm(out,plan,arm)
                gc.collect();rt.torch.cuda.empty_cache()
        if a.stage in ['evaluate','all']:summary(out,plan)
    for pin in plan['pins']:io.verify(pin)

def json_summary(plan):
    return dict(scene=plan['scene'],frames=plan['num_frames'],steps=300,test_views=len(plan['test_samples']),prepared=True,gpu_executed=False)

if __name__=='__main__':main()
