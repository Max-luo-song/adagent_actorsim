"""Same-state HUGSIM observation OFF/ON audit. No training, dynamics or policy run.

prepare -> export (native HUGSIM GPU only) -> audit (CPU) -> plot -> report.
No depth prior, z-buffer approximation or colored depth PNG can enter export.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
H=Path(os.environ.get('HUGSIM_NATIVE_ROOT','/inspire/hdd/project/intelligent-driving-agent/guoluosong-253108120129/workspace/lch/HUGSIM'))
DEFAULT=ROOT/'paper_assets_export/hugsim_vs_lidargs_gpu/geometric_audit_scene0383'
P=np.eye(4);P[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def read(p):return json.loads(p.read_text())

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def pose(r,t):
    m=np.eye(4);m[:3,:3]=Rotation.from_euler('XYZ',r).as_matrix();m[:3,3]=t;return m

def ego_from_info(info):return P@pose(info['ego_rot'],info['ego_pos'])@P.T

def box_center(box):
    """Archived actor translation is bottom center; world Z increases upward."""
    center=np.asarray(box[:3],dtype=float).copy();center[2]+=.5*box[5];return center

def corners(box):
    x,y,z,w,l,h,yaw=box
    local=np.array([[a,b,c] for a in [-l/2,l/2] for b in [-w/2,w/2] for c in [-h/2,h/2]])
    return local@Rotation.from_euler('z',yaw).as_matrix().T+box_center(box)

def box_entry(origin,directions,box):
    center=box_center(box);w,l,h,yaw=box[3:]
    r=Rotation.from_euler('z',yaw).as_matrix();o=(origin-center)@r;d=directions@r;half=np.array([l,w,h])/2
    parallel=np.abs(d)<1e-12
    ds=np.where(parallel,1.,d);a=(-half-o)/ds;b=(half-o)/ds
    lo=np.where(parallel,-np.inf,np.minimum(a,b));hi=np.where(parallel,np.inf,np.maximum(a,b))
    bad=np.any(parallel&(np.abs(o)>half),axis=1)
    near=np.max(lo,axis=1);far=np.min(hi,axis=1)
    valid=(~bad)&(far>=np.maximum(near,0))&(near>0)
    return np.where(valid,near,np.inf)

def nearest_surface(origin,box):
    w,l,h,yaw=box[3:];local=(origin-box_center(box))@Rotation.from_euler('z',yaw).as_matrix()
    return float(np.linalg.norm(np.maximum(np.abs(local)-np.array([l,w,h])/2,0)))

def prepare(out):
    import subprocess
    import imageio_ffmpeg
    import yaml
    archive=H/'outputs/benchmark/out/nusc_ltf/scene-0383_hard_00'
    infos=pickle.load((archive/'infos.pkl').open('rb'));executed=pickle.load((archive/'data.pkl').open('rb'))[0]['frames']
    selected=[0,3,6]
    camera_cfg=yaml.safe_load((H/'configs/sim/nuscenes_camera.yaml').read_text())
    rect_cfg=camera_cfg.get('cam_rect',dict(rot=[0,0,0],trans=[0,0,0]))
    rect=pose(np.deg2rad(rect_cfg['rot']),rect_cfg['trans'])
    entries=[]
    for index in selected:
        info=infos[index];params=info['cam_params']['CAM_FRONT'];k=np.eye(3);intr=params['intrinsic']
        k[0,0]=intr['W']/(2*np.tan(intr['fovx']/2));k[1,1]=intr['H']/(2*np.tan(intr['fovy']/2));k[0,2]=intr['cx'];k[1,2]=intr['cy']
        native_camera=pose(info['ego_rot'],info['ego_pos'])@rect # front v2c @ inverse(front v2c) cancels
        item=dict(index=index,timestamp_s=float(info['timestamp']),source_frame=int(round(info['timestamp']*4)),
            ego_to_world=ego_from_info(info).tolist(),native_camera_to_world=native_camera.tolist(),
            camera_to_world=(P@native_camera).tolist(),K=k.tolist(),boxes=info['obj_boxes'],ego_box=info['ego_box'],
            archive_info_frame=index,archive_data_frame_timestamp=float(executed[index]['time_stamp']),
            frame_alignment='infos/RGB precede action; data.pkl same index is post-action and is NOT paired')
        if not np.isclose(item['timestamp_s'],index*.25):raise ValueError('Unexpected archive clock')
        entries.append(item)
    tracked=[Path(__file__).resolve(),ROOT/'integrations/scene-platform/sensor_packets.py',ROOT/'integrations/scene-platform/optional_sensors.py',archive/'infos.pkl',archive/'data.pkl',archive/'video.mp4',H/'sim/hugsim_env/envs/hug_sim.py',H/'gaussian_renderer/__init__.py',H/'configs/benchmark/nuscenes/scene-0383-hard-00.yaml',H/'configs/sim/nuscenes_base.yaml',H/'configs/sim/nuscenes_camera.yaml',H/'configs/sim/kinematic.yaml']
    protocol=dict(schema='same_source_geometry_audit_v1',scene='nuScenes scene-0383',scenario='scene-0383_hard_00',
        camera='CAM_FRONT',fps=4.,frames=entries,primary_index=3,depth_required='native frozen HUGSIM render_pkg depth (RGB+ED+S)',
        pointcloud=dict(enabled=True,provider='camera_depth_pointcloud_v1',sensor_to_ego=np.eye(4).tolist(),camera_pixel_stride=2,min_range_m=.5,max_range_m=60.,minimum_opacity=.9),
        road=dict(semantic_class=0,forward_m=[2,20],lateral_m=[-4,4],plane_ransac_threshold_m=.1,artifact_threshold_m=.25,seed=0),
        actor_audit=dict(physical_reference='simulator OBB proxy (native collision uses its XY footprint)',range_reference='same camera ray OBB entry, expressed as distance to ego origin',in_box_tolerance_m=0.),
        sources=[dict(path=str(p),sha256=sha(p)) for p in tracked],baseline='same frozen RGB/depth and scene state, observation branch OFF',ours='same packet, calibrated pointcloud and geometry audit ON',training_executed=False,policy_executed=False)
    write(out/'protocol.json',protocol)
    for entry in entries:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(archive/'video.mp4'),'-vf',
            f'select=eq(n\\,{entry["index"]}),crop=800:450:800:0','-vsync','0','-frames:v','1','-y',
            str(out/f'archive_rgb_{entry["index"]:03d}.png')],check=True)
    write(out/'readiness.json',dict(archive_frames=len(infos),selected_indices=selected,selected_timestamps_s=[f['timestamp_s'] for f in entries],
        obstacles_per_selected_frame=[len(f['boxes']) for f in entries],numeric_render_depth_archived=False,
        gt_nearest_box_surface_to_ego_m=[[nearest_surface(np.asarray(f['ego_to_world'])[:3,3],b) for b in f['boxes']] for f in entries],
        dataset_depth_pt='UniDepthV2 preprocessing prior, not closed-loop render; rejected as observation replacement',
        native_forward_required=True,source_clock_offset_detected=True))
    print(json.dumps(read(out/'readiness.json')))

def export(out):
    import torch
    if not torch.cuda.is_available():
        write(out/'native_export_status.json',dict(status='not_executed',torch=torch.__version__,cuda_available=False,
            reason='Current execution host exposes no CUDA; stored numeric native render depth is absent. No depth-prior or point-rasterization substitution used.'))
        raise RuntimeError('Native HUGSIM forward requires accessible CUDA; current host CUDA=False')
    sys.path.insert(0,str(H))
    from omegaconf import OmegaConf
    from gaussian_renderer import GaussianModel,render
    from scene.obj_model import ObjModel
    from scene.cameras import Camera
    from PIL import Image
    protocol=read(out/'protocol.json')
    for pin in protocol['sources']:
        if sha(Path(pin['path']))!=pin['sha256']:raise ValueError('Frozen source changed: '+pin['path'])
    model_root=H/'dataset/nuscenes-export/scene-0383'
    cfg=OmegaConf.load(model_root/'cfg.yaml');scenario=OmegaConf.load(H/'configs/benchmark/nuscenes/scene-0383-hard-00.yaml')
    base=OmegaConf.load(H/'configs/sim/nuscenes_base.yaml');bg=GaussianModel(cfg.model.sh_degree,affine=cfg.affine)
    with torch.no_grad():
        state,_=torch.load(model_root/'scene.pth',map_location='cuda',weights_only=False);bg.restore(state,None)
        actors={};model_pins=[dict(path=str(model_root/'scene.pth'),sha256=sha(model_root/'scene.pth'))]
        for index,plan in enumerate(scenario.plan_list):
            asset=Path(base.realcar_path)/plan[5]/'gs.pth';obj=ObjModel(cfg.model.sh_degree,feat_mutable=False)
            state,_=torch.load(asset,map_location='cuda',weights_only=False);obj.restore(list(state),None);actors[f'agent_{index}']=obj
            model_pins.append(dict(path=str(asset),sha256=sha(asset)))
        for frame in protocol['frames']:
            planning={}
            for index,box in enumerate(frame['boxes']):
                m=np.eye(4);m[:3,:3]=Rotation.from_euler('y',-box[6]-np.pi/2).as_matrix();m[:3,3]=P[:3,:3].T@np.asarray(box[:3])
                planning[f'agent_{index}']=torch.tensor(m,dtype=torch.float32,device='cuda')
            k=np.eye(4);k[:3,:3]=frame['K']
            cam=Camera(800,450,np.zeros((450,800,3)),k,np.asarray(frame['native_camera_to_world']),'audit_front',timestamp=frame['timestamp_s'],dynamics={})
            packet=render(cam,None,bg,actors,{},torch.zeros(3,device='cuda'),planning=[planning,{}])
            rgb=packet['render'].clamp(0,1).detach().cpu().numpy().transpose(1,2,0)
            depth=packet['depth'][0].detach().cpu().numpy();alpha=packet['alphas'][0,:,:,0].detach().cpu().numpy()
            semantic=packet['feats'].argmax(0).detach().cpu().numpy()
            np.savez_compressed(out/f'native_{frame["index"]:03d}.npz',rgb=rgb,depth=depth,alpha=alpha,semantic=semantic)
            Image.fromarray((rgb*255).astype('uint8')).save(out/f'native_rgb_{frame["index"]:03d}.png')
    write(out/'native_export_status.json',dict(status='completed',native_frames=len(protocol['frames']),model_pins=model_pins,
        protocol_sha256=sha(out/'protocol.json'),depth_encoding='expected_camera_z_v1',
        original_renderer=str(H/'gaussian_renderer/__init__.py'),model_weights_updated=False,closed_loop_rerun=False))

def fit_plane(points,seed=0):
    if len(points)<50:return None
    rng=np.random.default_rng(seed);sample=points[rng.choice(len(points),min(10000,len(points)),replace=False)]
    best=None;best_n=0
    for _ in range(80):
        trip=sample[rng.choice(len(sample),3,replace=False)];normal=np.cross(trip[1]-trip[0],trip[2]-trip[0]);length=np.linalg.norm(normal)
        if length<1e-8:continue
        normal/=length
        if abs(normal[2])<.9:continue
        residual=(sample-trip[0])@normal;inside=np.abs(residual)<.1
        if inside.sum()>best_n:best_n=int(inside.sum());best=sample[inside]
    if best is None:return None
    center=best.mean(0);_,_,v=np.linalg.svd(best-center,full_matrices=False);normal=v[-1];normal*=np.sign(normal[2])
    residual=(points-center)@normal
    return dict(points=len(points),plane_center=center.tolist(),plane_normal=normal.tolist(),
        rmse_all_m=float(np.sqrt(np.mean(residual**2))),p95_abs_m=float(np.percentile(np.abs(residual),95)),
        fraction_above_025m=float(np.mean(np.abs(residual)>.25)))

def audit(out):
    import torch
    sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
    from sensor_packets import PointCloudSource,to_model_input
    protocol=read(out/'protocol.json');results=[]
    status=read(out/'native_export_status.json')
    if status.get('status')!='completed' or status.get('protocol_sha256')!=sha(out/'protocol.json'):
        raise RuntimeError('No completed native forward for this frozen protocol; refusing observation metrics')
    for frame in protocol['frames']:
        index=frame['index'];data=np.load(out/f'native_{index:03d}.npz',allow_pickle=False)
        rgb=data['rgb'];c2w=np.asarray(frame['camera_to_world']);k=np.asarray(frame['K']);ego=np.asarray(frame['ego_to_world'])
        packet=dict(ego_to_world=ego,timestamp_s=frame['timestamp_s'],source_frame=frame['source_frame'],model_cache_token=f'frame-{index}',
            camera_order=['CAM_FRONT'],cameras={'CAM_FRONT':dict(rgb=rgb,depth=data['depth'],depth_alpha=data['alpha'],K=k,camera_to_world=c2w,depth_encoding='expected_camera_z_v1')})
        session=SimpleNamespace(spec=SimpleNamespace(fps=4.),generation='scene0383-frozen-replay',revision=0)
        before=torch.tensor(rgb.transpose(2,0,1).copy());before_hash=hashlib.sha256(before.numpy().tobytes()).hexdigest()
        assert PointCloudSource(dict(enabled=False)).capture(session,packet) is None
        cloud=PointCloudSource(protocol['pointcloud']).capture(session,packet)
        world=to_model_input(cloud,coordinates='world',expected_source_frame=index,expected_generation=session.generation,expected_revision=0)['points'].astype(float)
        if len(world)==0:raise ValueError('No valid native-depth pointcloud; cannot report a zero-error result')
        local=(world-ego[:3,3])@ego[:3,:3]
        camera=(world-c2w[:3,3])@c2w[:3,:3];pixels=camera@k.T;pixels=pixels[:,:2]/pixels[:,2:]
        stride=2;yy,xx=np.mgrid[0:450:stride,0:800:stride];z=data['depth'][yy,xx].ravel();a=data['alpha'][yy,xx].ravel()
        cam_xyz=np.c_[xx.ravel(),yy.ravel(),np.ones(z.size)]@np.linalg.inv(k).T*z[:,None]
        raw_world=cam_xyz@c2w[:3,:3].T+c2w[:3,3];ranges=np.linalg.norm(raw_world-ego[:3,3],axis=1)
        good=np.isfinite(raw_world).all(1)&np.isfinite(a)&(z>0)&(a>=.9)&(ranges>=.5)&(ranges<=60.)
        reference_pixels=np.c_[xx.ravel(),yy.ravel()][good]
        if len(reference_pixels)!=len(world):raise ValueError('Point mask/order mismatch')
        closure=float(np.sqrt(np.mean(np.sum((pixels-reference_pixels)**2,axis=1))))
        after=torch.tensor(packet['cameras']['CAM_FRONT']['rgb'].transpose(2,0,1).copy())
        checks={}
        for name,kw in [('frame',dict(expected_source_frame=index+1)),('generation',dict(expected_generation='stale')),('revision',dict(expected_revision=1))]:
            try:to_model_input(cloud,**kw);checks[name]=False
            except ValueError:checks[name]=True
        for name,change in [('clock',lambda p:p.update(timestamp_s=p['timestamp_s']+.1)),('pose',lambda p:p['ego_to_world'].__setitem__((0,0),2.))]:
            bad=copy.deepcopy(packet);change(bad)
            try:PointCloudSource(protocol['pointcloud']).capture(session,bad);checks[name]=False
            except ValueError:checks[name]=True
        rays=np.c_[reference_pixels,np.ones(len(world))]@np.linalg.inv(k).T;rays/=np.linalg.norm(rays,axis=1)[:,None];rays=rays@c2w[:3,:3].T
        entries=np.array([box_entry(c2w[:3,3],rays,b) for b in frame['boxes']]);closest=entries.argmin(0);actor_metrics=[]
        for number,box in enumerate(frame['boxes']):
            mask=np.isfinite(entries[number])&(closest==number);w,l,h,yaw=box[3:]
            box_local=(world-box_center(box))@Rotation.from_euler('z',yaw).as_matrix()
            inside=np.all(np.abs(box_local)<=np.array([l,w,h])/2,axis=1)
            expected=c2w[:3,3]+rays[mask]*entries[number,mask,None]
            delta=np.linalg.norm(world[mask]-ego[:3,3],axis=1)-np.linalg.norm(expected-ego[:3,3],axis=1)
            actor_metrics.append(dict(actor_index=number,sim_box=box,gt_nearest_surface_to_ego_m=nearest_surface(ego[:3,3],box),
                target_ray_valid_points=int(mask.sum()),points_inside_obb=int((mask&inside).sum()),
                in_box_fraction=float(inside[mask].mean()) if mask.any() else None,
                median_ray_surface_distance_bias_m=float(np.median(delta)) if len(delta) else None,
                median_abs_ray_surface_distance_bias_m=float(np.median(np.abs(delta))) if len(delta) else None,
                semantics='OBB-envelope consistency, not mesh surface ground truth; occlusion and box looseness can affect residual'))
        sem=data['semantic'][yy,xx].ravel()[good]
        road=(sem==0)&(local[:,0]>=2)&(local[:,0]<=20)&(np.abs(local[:,1])<=4)
        plane=fit_plane(local[road]);result=dict(index=index,timestamp_s=frame['timestamp_s'],camera=protocol['camera'],points=len(world),
            reprojection_rmse_px=closure,contracts=checks,off_returns_none=True,rgb_input_tensor_unchanged=bool(torch.equal(before,after)),
            rgb_input_sha256=before_hash,policy_executed=False,actor_metrics=actor_metrics,road_plane=plane,
            native_input_sha256=sha(out/f'native_{index:03d}.npz'))
        np.savez_compressed(out/f'audit_cloud_{index:03d}.npz',xyz_world=world,xyz_ego=local,pixels=pixels,road=road)
        write(out/f'audit_{index:03d}.json',result);results.append(result)
    write(out/'results.json',dict(protocol_sha256=sha(out/'protocol.json'),frames=results,scope='corrected bottom-center OBB, same-state geometric audit; no reconstruction-quality gain claim'))
    table=[]
    for f in results:
        table.append(dict(frame=f['index'],timestamp_s=f['timestamp_s'],actor='all',metric='reprojection_rmse_px',value=f['reprojection_rmse_px'],source=str(out/f'audit_{f["index"]:03d}.json')))
        for actor in f['actor_metrics']:
            for name in ['gt_nearest_surface_to_ego_m','points_inside_obb','in_box_fraction','median_ray_surface_distance_bias_m','median_abs_ray_surface_distance_bias_m']:
                table.append(dict(frame=f['index'],timestamp_s=f['timestamp_s'],actor=actor['actor_index'],metric=name,value=actor[name],source=str(out/f'audit_{f["index"]:03d}.json')))
        if f['road_plane']:
            table.append(dict(frame=f['index'],timestamp_s=f['timestamp_s'],actor='road',metric='road_plane_rmse_m',value=f['road_plane']['rmse_all_m'],source=str(out/f'audit_{f["index"]:03d}.json')))
    with (out/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    readiness=read(out/'readiness.json');readiness.update(box_z_convention='bottom-center; vertical extent [z,z+dz]',gt_nearest_box_surface_to_ego_m=[[nearest_surface(np.asarray(f['ego_to_world'])[:3,3],b)for b in f['boxes']]for f in protocol['frames']]);write(out/'readiness.json',readiness)
    ablation(out,protocol,results)

def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from PIL import Image
    protocol=read(out/'protocol.json');frame=next(f for f in protocol['frames'] if f['index']==protocol['primary_index'])
    n=frame['index'];result=read(out/f'audit_{n:03d}.json');cloud=np.load(out/f'audit_cloud_{n:03d}.npz');rgb=Image.open(out/f'native_rgb_{n:03d}.png')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(16,6),constrained_layout=True)
    axes[0].imshow(rgb);axes[0].set_title('(a) HUGSIM RGB observation');axes[0].axis('off')
    axes[1].imshow(rgb);distance=np.linalg.norm(cloud['xyz_ego'],axis=1);pixels=cloud['pixels'];step=max(1,len(pixels)//20000)
    draw=axes[1].scatter(pixels[::step,0],pixels[::step,1],c=distance[::step],cmap='viridis',vmin=0,vmax=40,s=.5,rasterized=True)
    axes[1].set_title('(b) Calibrated pointcloud overlay');axes[1].axis('off')
    for b in frame['boxes']:
        c=corners(b);camera=(c-np.asarray(frame['camera_to_world'])[:3,3])@np.asarray(frame['camera_to_world'])[:3,:3];uv=camera@np.asarray(frame['K']).T;uv=uv[:,:2]/uv[:,2:]
        if (camera[:,2]>0).all():
            from scipy.spatial import ConvexHull
            hull=uv[ConvexHull(uv).vertices]
            for ax in axes[:2]:ax.add_patch(Polygon(hull,closed=True,fill=False,edgecolor='#d89000',lw=1.2))
    p=cloud['xyz_ego'];axes[2].scatter(p[::step,1],p[::step,0],c=distance[::step],s=1,cmap='viridis',vmin=0,vmax=40,rasterized=True)
    ego=np.asarray(frame['ego_to_world']);ego_origin=ego[:3,3]
    for j,b in enumerate(frame['boxes']):
        c=(corners(b)-ego_origin)@ego[:3,:3];from scipy.spatial import ConvexHull
        xy=np.c_[c[:,1],c[:,0]];hull=xy[ConvexHull(xy).vertices];axes[2].add_patch(Polygon(hull,closed=True,fill=False,edgecolor='#c16e00',lw=2))
        m=result['actor_metrics'][j];axes[2].text(c[:,1].mean(),c[:,0].max()+.25,f'Actor {j}: N={m["points_inside_obb"]}',ha='center',va='bottom',fontsize=9,bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1.5))
    axes[2].add_patch(Polygon([[-.8,-1.5],[.8,-1.5],[.8,1.5],[-.8,1.5]],facecolor='#334d68'));axes[2].text(0,-2.5,'Ego',ha='center')
    axes[2].set(xlim=(10,-10),ylim=(-4,28),xlabel='Left (m)',ylabel='Forward (m)',title='(c) BEV geometric audit');axes[2].set_aspect('equal');axes[2].grid(alpha=.2)
    fig.colorbar(draw,ax=axes[:2],label='Distance to ego origin (m)',shrink=.55)
    plane=result['road_plane'];caption=f'scene-0383 / hard / t={frame["timestamp_s"]:.2f} s | reprojection RMSE={result["reprojection_rmse_px"]:.2e} px'
    if plane:caption+=f' | road plane RMSE={plane["rmse_all_m"]:.3f} m'
    fig.suptitle(caption,fontsize=12)
    for ext in ['png','pdf']:fig.savefig(out.parent/f'fig4_1_geometric_audit_comparison.{ext}',dpi=300)
    plt.close(fig)

def report(out):
    return ablation_report(out)

def pending_report(out):
    """Change paper scope without presenting unexecuted measurements as results."""
    import shutil
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    protocol=read(out/'protocol.json');ready=read(out/'readiness.json')
    previous=out/'previous_cross_dataset_narrative';previous.mkdir(exist_ok=True)
    for name in ['section_4_1_draft.md','hugsim_vs_lidargs_summary.md','hugsim_vs_lidargs_summary.csv']:
        src=out.parent/name
        if src.is_file() and not (previous/name).exists():shutil.copy2(src,previous/name)
    rows=[]
    for f,distances in zip(protocol['frames'],ready['gt_nearest_box_surface_to_ego_m']):
        for index,value in enumerate(distances):rows.append(dict(frame=f['index'],timestamp_s=f['timestamp_s'],actor=index,metric='sim_obb_gt_nearest_surface_to_ego_m',value=value,status='归档物理参考已计算；不是观测距离偏差',source=str(out/'protocol.json')))
        for metric in ['observation_reprojection_rmse_px','observation_actor_distance_bias_m','observation_in_box_points','observation_road_plane_rmse_m','rgb_input_tensor_invariance']:
            rows.append(dict(frame=f['index'],timestamp_s=f['timestamp_s'],actor='all',metric=metric,value='',status='待原生HUGSIM数值深度导出；本轮未实测',source=str(out/'native_export_status.json')))
    with (out.parent/'hugsim_vs_lidargs_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    body='''## 4.1 可选点云观测与同源三维几何审计

场景编辑改变交通参与者的空间占位，闭环执行进一步改变自车观察位置。仅检查RGB外观难以显式核验渲染车辆与物理包围框之间的距离关系，也难以定位道路深度中的局部悬浮与穿模。本文在HUGSIM已有RGB、深度和语义输出之上，引入旁路解耦的校准点云观测与三维几何审计，将视觉观测、车辆包围框和道路表面组织到统一的米制坐标系。

观测支路使用相机内外参及自车位姿，将期望相机Z深度转换为三维点，并携带帧号、时间戳、场景代次及修订号。该观测开关与训练态DepthLoss独立：前者读取冻结场景并形成审计记录，后者在训练阶段约束场景几何。纯视觉输入适配层继续使用原有RGB与标定信息，点云不作为控制器的附加测量张量。

实验固定nuScenes scene-0383_hard_00的同一闭环归档，选择第0、3、6帧，即0、0.75和1.5秒，每帧均有两辆交互车。比较两条路径：原生观察路径关闭点云审计；本文路径对相同RGB、深度、相机和参与者状态开启校准点云与审计。执行前状态与RGB按infos时间配对；动作执行后的data记录不与相同行号的RGB混用。重建权重、参与者轨迹与控制行为在两条路径中保持固定。

空间闭合以像素深度反投影和重投影的RMSE衡量。动态几何审计将同一像素射线的仿真包围框入射面与观测点分别换算为距自车原点的距离，再计算中位偏差，并同时报告框内点数及覆盖比例，避免混淆框中心与可见表面。路面一致性在语义路面类别、前方2–20米及横向±4米的固定区域内拟合平面，并对全部区域点计算残差RMSE。该指标刻画重建道路的内部平面性；包围框指标刻画仿真包络一致性。

| 表4-1 对比维度 | 原版HUGSIM观察路径 | 本文审计支路 |
|---|---|---|
| 输出模态 | RGB、深度、语义 | 同一输出及校准点云、空间审计记录 |
| 纯视觉控制器隔离 | 原有视觉接口 | 点云旁路；RGB输入张量不变性检查 |
| 同源坐标闭合RMSE | 未提供该自动审计项 | 待本场景原生深度前向实测 |
| 动态障碍物距离偏差 | 未提供该审计统计 | 待实测中位偏差、框内点数与覆盖比例 |
| 路面几何一致性 | 未提供该审计统计 | 待实测固定路面ROI全点平面残差RMSE |

**图4-1正式图注：** nuScenes scene-0383同一交互帧的三维几何审计。(a)HUGSIM原生RGB渲染与仿真车辆框投影；(b)按自车物理距离着色的校准点云重投影；(c)统一自车坐标系中的观测点、Ego与仿真包围框俯视图。各面板共享同一场景状态、相机和参与者轨迹，用于展示显式几何可审计性。
'''
    (out.parent/'section_4_1_draft.md').write_text(body)
    summary='''# 同源几何审计执行记录

论文叙事已改为scene-0383同源观察审计，不再引用nuScenes/Qcraft/LiDARGS跨数据集性能对照。旧稿仅保存在geometric_audit_scene0383/previous_cross_dataset_narrative中。

已完成：选定hard场景的0/3/6帧、核对同步状态和两个参与者、抽取同帧CAM_FRONT归档RGB、计算仿真框物理参考距离，完成独立前向/审计/绘图脚本。

未完成：原生渲染数值深度及其派生点云审计。当前执行进程的cu118环境CUDA=False，前向退出1；远程Runner离线。归档闭环只保存RGB视频及状态；source depth/*.pt来自UniDepthV2预处理，不替代渲染深度。因此本次不填写观测重投影、距离偏差、覆盖率、路面残差，不生成伪Ours点云面板。

actual命令、退出码与耗时见geometric_audit_scene0383/execution.json。现有4090回传CUDA=True属于此前另一执行环境，本轮失败不推翻该历史事实。恢复4090连接后运行：

```bash
python3 integrations/geometric-observation-audit/run.py --gpu 0
```

全部阶段通过后自动生成fig4_1_geometric_audit_comparison.png/.pdf，并将真实同源指标写回本目录的论文稿与CSV。
'''
    (out.parent/'hugsim_vs_lidargs_summary.md').write_text(summary)
    # A real archive-input preview, deliberately NOT the requested pointcloud comparison.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for ax,frame in zip(axes,protocol['frames']):
        ax.imshow(Image.open(out/f'archive_rgb_{frame["index"]:03d}.png'))
        c2w=np.asarray(frame['camera_to_world']);k=np.asarray(frame['K'])
        for j,box in enumerate(frame['boxes']):
            camera=(corners(box)-c2w[:3,3])@c2w[:3,:3]
            uv=camera@k.T;uv=uv[:,:2]/uv[:,2:]
            if (camera[:,2]>0).all():ax.add_patch(Polygon(uv[ConvexHull(uv).vertices],closed=True,fill=False,edgecolor='#ec9a00',lw=1.3))
        ax.set_title(f'Frame {frame["index"]} | t={frame["timestamp_s"]:.2f} s');ax.axis('off')
    fig.suptitle('scene-0383 hard: archived RGB and synchronized simulator boxes',fontsize=13)
    for ext in ['png','pdf']:fig.savefig(out/f'archive_input_preview_300dpi.{ext}',dpi=300)
    plt.close(fig)

METHOD_A='HUGSIM Raw Archive Naive Check'
METHOD_B='HUGSIM Monocular Prior: UniDepthV2'
METHOD_O='Contract-Aligned 3DGS Point Cloud + Ray-OBB Audit'

def actor_statistics(world,pixels,c2w,k,ego,boxes,reference='ray'):
    """One implementation/mask policy for every eligible pointcloud/box pairing."""
    rays=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(k).T
    rays/=np.linalg.norm(rays,axis=1)[:,None];rays=rays@c2w[:3,:3].T
    entries=np.asarray([box_entry(c2w[:3,3],rays,b)for b in boxes]);closest=entries.argmin(0);rows=[]
    for j,b in enumerate(boxes):
        mask=np.isfinite(entries[j])&(closest==j);w,l,h,yaw=b[3:]
        local=(world-box_center(b))@Rotation.from_euler('z',yaw).as_matrix()
        inside=np.all(np.abs(local)<=np.array([l,w,h])/2,axis=1)
        measured=np.linalg.norm(world[mask]-ego[:3,3],axis=1)
        expected=(np.repeat(np.linalg.norm(box_center(b)-ego[:3,3]),int(mask.sum()))if reference=='center'else np.linalg.norm(c2w[:3,3]+rays[mask]*entries[j,mask,None]-ego[:3,3],axis=1))
        delta=measured-expected
        rows.append(dict(actor_index=j,target_ray_valid_points=int(mask.sum()),points_inside_obb=int((mask&inside).sum()),in_box_fraction=float(inside[mask].mean())if mask.any()else None,median_ray_surface_distance_bias_m=float(np.median(delta))if len(delta)else None,median_abs_ray_surface_distance_bias_m=float(np.median(np.abs(delta)))if len(delta)else None,reference=reference,box_z_convention='bottom-center; [z,z+height]'))
    return rows

def camera_alignment(target,source,translation_tolerance_m=1e-6,rotation_tolerance_rad=1e-6):
    a=np.asarray(target);b=np.asarray(source);translation=float(np.linalg.norm(a[:3,3]-b[:3,3]));rotation=float(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())
    return dict(translation_m=translation,rotation_rad=rotation,matched=translation<=translation_tolerance_m and rotation<=rotation_tolerance_rad,translation_tolerance_m=translation_tolerance_m,rotation_tolerance_rad=rotation_tolerance_rad)

def prior_alignment_audit(out,protocol):
    """Read original .pt only at original cameras; never pose-warp it to hard_00."""
    import torch,yaml
    cfg_path=H/'dataset/nuscenes-export/scene-0383/cfg.yaml'
    source=Path(yaml.safe_load(cfg_path.read_text())['source_path'])if cfg_path.exists()else out/'replay_inputs/prior'
    if not(source/'meta_data.json').exists():source=out/'replay_inputs/prior'
    meta=read(source/'meta_data.json');frames=[f for f in meta['frames']if '/CAM_FRONT/'in f['rgb_path']]
    alignment=[];standalone=[]
    for target in protocol['frames']:
        nearest_time=min(frames,key=lambda f:abs(float(f['timestamp'])-target['timestamp_s']))
        nearest_pose=min(frames,key=lambda f:np.linalg.norm(np.asarray(f['camtoworld'])[:3,3]-np.asarray(target['native_camera_to_world'])[:3,3]))
        row={'frame':target['index'],'target_timestamp_s':target['timestamp_s'],'nearest_time_rgb':nearest_time['rgb_path'],'source_timestamp_s':float(nearest_time['timestamp']),'timestamp_difference_s':float(nearest_time['timestamp']-target['timestamp_s']),'time_corresponding_pose':camera_alignment(target['native_camera_to_world'],nearest_time['camtoworld']),'closest_translation_rgb':nearest_pose['rgb_path'],'closest_translation_pose':camera_alignment(target['native_camera_to_world'],nearest_pose['camtoworld']),'source_actor_count':len(nearest_time.get('dynamics',{})),'hard_actor_count':len(target['boxes']),'intrinsics_scaled_can_fix_extrinsics':False}
        row['paired_eligible']=False
        row['reason']='No strictly matching camera extrinsics; original captured participant content also differs from edited hard_00. Paired actor/road accuracy unavailable; no cross-pose depth substitution.'
        if row['time_corresponding_pose']['matched']:
            row['reason']='Pose matched, but original dynamic content is not certified equivalent to hard_00 inserted actors; no paired depth substitution.'
        rel=Path(nearest_time['rgb_path']);depth_file=source/str(rel).replace('images/','depth/').replace('.jpg','.pt').replace('.png','.pt');row['depth_exists']=depth_file.is_file();alignment.append(row)
        if not depth_file.exists():continue
        depth=torch.load(depth_file,map_location='cpu',weights_only=False)
        if not isinstance(depth,torch.Tensor)or depth.ndim!=2:raise ValueError('Expected original UniDepthV2 2D camera-Z tensor')
        z=depth.detach().numpy().astype(float);height,width=z.shape;k=np.asarray(nearest_time['intrinsics'])[:3,:3].copy();sx=width/nearest_time['width'];sy=height/nearest_time['height'];k[0,0]*=sx;k[1,1]*=sy;k[0,2]=(k[0,2]+.5)*sx-.5;k[1,2]=(k[1,2]+.5)*sy-.5
        yy,xx=np.mgrid[0:height:2,0:width:2];z=z[yy,xx].ravel();pixels=np.c_[xx.ravel(),yy.ravel()];camera=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(k).T*z[:,None]
        c2w=P@np.asarray(nearest_time['camtoworld']);world=camera@c2w[:3,:3].T+c2w[:3,3]
        # Local original-camera rig coordinates: not the diverged closed-loop ego.
        local=camera@P[:3,:3].T
        good=np.isfinite(world).all(1)&(z>0)&(np.linalg.norm(local,axis=1)>=.5)&(np.linalg.norm(local,axis=1)<=60.)
        projected=camera[good]@k.T;projected=projected[:,:2]/projected[:,2:]
        sem_file=source/str(rel).replace('images/','semantics/').replace('.jpg','.npy').replace('.png','.npy');plane=None
        if sem_file.exists():
            sem=np.load(sem_file,allow_pickle=False)
            if sem.shape!=(height,width):raise ValueError('Original semantic/depth resolution mismatch')
            semantic=sem[yy,xx].ravel()[good];q=local[good];road=(semantic==0)&(q[:,0]>=2)&(q[:,0]<=20)&(np.abs(q[:,1])<=4);plane=fit_plane(q[road])
        standalone.append(dict(target_frame_label=target['index'],original_timestamp_s=float(nearest_time['timestamp']),depth_file=str(depth_file),depth_sha256=sha(depth_file),depth_shape=list(depth.shape),K_at_depth_resolution=k.tolist(),points=int(good.sum()),reprojection_rmse_px=float(np.sqrt(np.mean(np.sum((projected-pixels[good])**2,axis=1)))),road_plane=plane,actor_metrics=None,paired_with_hard00=False,scope='Original capture camera only; camera-rig origin, not closed-loop ego. Road statistic is a separate self-check, not a matched baseline comparison.'))
    answer=dict(method=METHOD_B,alignment=alignment,original_capture_self_checks=standalone,source_metadata=dict(path=str(source/'meta_data.json'),sha256=sha(source/'meta_data.json')),producer=dict(path=str(H/'data/utils/estimate_depth.py'),sha256=sha(H/'data/utils/estimate_depth.py')if(H/'data/utils/estimate_depth.py').exists()else None),paired_frame_count=0,reason='No strict same-state pair in available native cache; N/A is not zero error',cuda_initialized=bool(torch.cuda.is_initialized()))
    write(out/'unidepth_alignment.json',answer);return answer

def flatten_comparison(method,frame,actors,closure,plane,scope,paired=True):
    row=dict(method=method,frame=frame['index'],timestamp_s=frame['timestamp_s'],scope=scope,paired_eligible=paired,coordinate_rmse_px=closure,road_plane_rmse_m=plane['rmse_all_m']if plane else None)
    for j in (0,1):
        a=actors[j]if actors is not None else {}
        for name,key in [('delta_d_m','median_ray_surface_distance_bias_m'),('median_abs_delta_d_m','median_abs_ray_surface_distance_bias_m'),('points_inside_obb','points_inside_obb'),('in_box_fraction','in_box_fraction'),('ray_points','target_ray_valid_points')]:row[f'actor{j}_{name}']=a.get(key)
    return row

def write_csv(path,rows):
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def ablation(out,protocol,results):
    pin=next(p for p in protocol['sources']if Path(p['path']).name=='data.pkl');data_path=Path(pin['path'])
    if not data_path.exists():data_path=out/'replay_inputs/archive/data.pkl'
    if sha(data_path)!=pin['sha256']:raise ValueError('Original data.pkl bytes changed; no naive baseline substitution')
    executed=pickle.load(data_path.open('rb'))[0]['frames'];details=[]
    for frame,result in zip(protocol['frames'],results):
        n=frame['index'];cloud=np.load(out/f'audit_cloud_{n:03d}.npz',allow_pickle=False);world=cloud['xyz_world'];pixels=cloud['pixels'];ego=np.asarray(frame['ego_to_world']);c2w=np.asarray(frame['camera_to_world']);k=np.asarray(frame['K']);post=executed[n]
        for method,boxes,reference in [(METHOD_A,post['obj_boxes'],'center'),('A decomposition: row mismatch only',post['obj_boxes'],'ray'),('A decomposition: center range only',frame['boxes'],'center'),(METHOD_O,frame['boxes'],'ray')]:
            actors=actor_statistics(world,pixels,c2w,k,ego,boxes,reference)
            if method==METHOD_O:
                for a,b in zip(actors,result['actor_metrics']):
                    for key in ['points_inside_obb','in_box_fraction','median_ray_surface_distance_bias_m','median_abs_ray_surface_distance_bias_m']:
                        if a[key]is not None and not np.isclose(a[key],b[key],atol=1e-8):raise ValueError('Common evaluator differs from Ours audit')
            row=flatten_comparison(method,frame,actors,result['reprojection_rmse_px'],result['road_plane'],'post-action row + center range'if method==METHOD_A else reference)
            row.update(box_timestamp_s=float(post['time_stamp'])if boxes is post['obj_boxes']else frame['timestamp_s'],frame_pairing='post-action same row'if boxes is post['obj_boxes']else'pre-action infos',point_mask='same native positive-Z, alpha>=0.9, range0.5..60m, stride2',road_mask='same native semantic road and ego 2..20m,+/-4m; unchanged across A/Ours')
            details.append(row)
    prior=prior_alignment_audit(out,protocol)
    for frame in protocol['frames']:
        row=flatten_comparison(METHOD_B,frame,None,None,None,'unavailable: no strict same-pose/same-content native counterpart',False)
        row.update(box_timestamp_s=None,frame_pairing='not paired',point_mask='not evaluated on closed-loop frames',road_mask='not evaluated on closed-loop frames');details.append(row)
    write_csv(out/'ablation_frame_details.csv',details)
    keys=[k for k in details[0]if k=='coordinate_rmse_px'or k=='road_plane_rmse_m'or k.startswith('actor')];means=[]
    for method in [METHOD_A,METHOD_B,METHOD_O]:
        rows=[r for r in details if r['method']==method];row=dict(method=method,frames='0,3,6',paired_frame_count=sum(r['paired_eligible']for r in rows),aggregation='equal-weight mean of per-frame statistics, not pooled points')
        for key in keys:
            values=[r[key]for r in rows if r[key]is not None];row[key]=float(np.mean(values))if values else None
        row['availability']='measured'if method!=METHOD_B else'not comparable: no strict camera/content match';means.append(row)
    write_csv(out.parent/'table_4_2_ablation.csv',means)
    write_csv(out/'ours_frame_stability.csv',[r for r in details if r['method']==METHOD_O])
    write(out/'ablation_results.json',dict(means=means,details=details,baseline_B=prior,box_z_convention='bottom_center_[z,z+dz]',native_cache_protocol_sha256=sha(out/'protocol.json'),input_native_hashes={str(out/f'native_{f["index"]:03d}.npz'):sha(out/f'native_{f["index"]:03d}.npz')for f in protocol['frames']},metric_scope='OBB-envelope proxy/internal road planarity, not independent depth or mesh ground truth; A is a reproduced naive audit, not an official HUGSIM accuracy baseline',road_and_closure_expectation='A and Ours use identical points: closure and road statistics must agree; no fabricated improvement',gpu_executed=False,training_executed=False))

def ablation_report(out):
    data=read(out/'ablation_results.json');results=read(out/'results.json')['frames'];rows=data['means']
    columns=[('coordinate_rmse_px','坐标闭合RMSE↓/px',False),('actor0_delta_d_m','车0 Δd→0/m',True),('actor0_median_abs_delta_d_m','车0 中位|Δd|↓/m',False),('actor0_points_inside_obb','车0框内N↑',False),('actor0_in_box_fraction','车0占比↑',False),('actor1_delta_d_m','车1 Δd→0/m',True),('actor1_median_abs_delta_d_m','车1 中位|Δd|↓/m',False),('actor1_points_inside_obb','车1框内N↑',False),('actor1_in_box_fraction','车1占比↑',False),('road_plane_rmse_m','路面RMSE↓/m',False)]
    def formatted(row,key,absolute):
        value=row[key]
        if value is None:return 'N/A'
        valid=[r[key]for r in rows if r[key]is not None];larger=key.endswith('points_inside_obb')or key.endswith('in_box_fraction');scores=[abs(x)if absolute else x for x in valid];best=(max(scores)if larger else min(scores));text=f'{value:.4f}'if key!='coordinate_rmse_px'else f'{value:.2e}'
        return '**'+text+'**'if np.isclose(abs(value)if absolute else value,best,rtol=1e-8,atol=1e-12)else text
    table='| 方法 | '+' | '.join(c[1]for c in columns)+' |\n|---|'+'---:|'*len(columns)+'\n'
    for label,row in zip(['Baseline A：归档同行号＋框中心','Baseline B：UniDepthV2','Ours：契约配对＋Ray-OBB'],rows):table+='| '+label+' | '+' | '.join(formatted(row,k,a)for k,_,a in columns)+' |\n'
    stable='| 帧 | 时间/s | 闭合RMSE/px | 车0 Δd/m | 车0中位|Δd|/m | 车0 N/占比 | 车1 Δd/m | 车1中位|Δd|/m | 车1 N/占比 | 路面RMSE/m |\n|---|---:|---:|---:|---:|---|---:|---:|---|---:|\n'
    for f in results:
        a,b=f['actor_metrics'];plane=f['road_plane'];stable+=f'| {f["index"]} | {f["timestamp_s"]:.2f} | {f["reprojection_rmse_px"]:.2e} | {a["median_ray_surface_distance_bias_m"]:.4f} | {a["median_abs_ray_surface_distance_bias_m"]:.4f} | {a["points_inside_obb"]}/{a["in_box_fraction"]:.4f} | {b["median_ray_surface_distance_bias_m"]:.4f} | {b["median_abs_ray_surface_distance_bias_m"]:.4f} | {b["points_inside_obb"]}/{b["in_box_fraction"]:.4f} | {plane["rmse_all_m"]:.4f} |\n'
    body='''## 4.1 同源点云观测与显式几何审计

本实验固定 nuScenes scene-0383_hard_00、CAM_FRONT 第0/3/6帧（0/0.75/1.5秒），直接复用原版HUGSIM已导出的RGB、期望相机Z深度、opacity与语义。未重新训练3DGS、未重跑驾驶策略、未新增编译依赖。纯视觉RGB输入在审计开关前后保持逐元素一致。

### 表4-1 机制对比

| 对比维度 | 原版HUGSIM实际机制边界 | 本文显式审计支路 |
|---|---|---|
| 观察输出 | RGB、深度和语义以2D相机图像空间输出；系统另有场景点云 | 同一原生深度经内外参与自车变换生成带契约的米制观测点云 |
| 同步与坐标 | infos为执行前状态，data同一行是执行后状态；原生输出不执行本节的点云反投影闭合审计 | 显式配对执行前infos、相机、时间戳和场景版本，验证反投影/重投影闭合 |
| 参与者几何 | 预设参与者框按仿真步进行XY平面碰撞判定；背景另有点云碰撞检查 | 使用底中心[z,z+dz]三维OBB，同射线入射面测距、框内点数及覆盖率 |
| 路面观察 | 语义渲染输出像素类别；原版另有道路/背景几何机制 | 语义路面与自车前方2–20m、横向±4m固定ROI联合筛选，报告全ROI点平面残差 |

### 表4-2 同源定量消融对比

'''+table+'''
表注：Δd为观测点距自车原点的距离减参考距离后的逐帧中位数；中位|Δd|为绝对残差的中位数，不等同于|中位Δd|。均值是三帧统计量的等权均值。粗体按每列实测值选优，签名偏差按离0远近选优；并列同时加粗。点数为像素stride=2和共同有效掩码下的点数，不是独立LiDAR采样数。

Baseline A是本实验复现的朴素核验方式，不是原版HUGSIM官方发布的精度算法：使用data.pkl同行的动作后参与者框及几何中心距离。分解项“仅同行号错位”和“仅框中心测距”见ablation_frame_details.csv。所有方法统一修正底中心高度；不把原先错误高度作为故意做差的基线。A与Ours共用同一数值深度，因此坐标闭合及路面残差相同是预期结果，不代表本文提升了重建深度精度。几何入射面与中心测距具有不同参考定义，差值反映核验口径纠偏，不能解释为两种深度估计器的公平真值误差排名。

Baseline B在三个闭环帧上均无严格同位姿、同参与者内容的对应深度。原始第0帧相机与闭环相机存在0.3m垂向平移；后续帧存在轨迹/姿态差。原始采集图像也不含hard_00插入的两辆车。内参缩放不能消除这些差异，故表中N/A表示不可比，不是零误差。原始采集帧的UniDepthV2自检和逐帧位姿/时间差单列于unidepth_alignment.json，绝不将该深度替换到偏航闭环图像上。本次资料不足以形成三方法全数值的同状态深度精度排名。

### Ours 连续三帧稳定性

'''+stable+'''
OBB的归档z来自参与者放置原点，竖向范围按[z,z+dz]解释；各函数共享同一几何中心z+0.5dz。修正覆盖包围框入射、最近表面、框内判断及图像投影。该框是仿真包络，并非精确mesh或独立测绘真值；路面RMSE刻画内部平面性，不能代替独立道路真值误差。重投影闭合主要检验变换实现，不验证深度的物理真实性。

**图4-1：** 同一第3帧的(a)RGB与修正底中心OBB投影；(b)校准点云重投影；(c)统一自车系BEV，标签位于各框上方并带半透明白底。图为300DPI PNG和矢量PDF。所有统计均来自冻结的真实数值渲染缓存。
'''
    prior=data['baseline_B'];appendix='\n### UniDepthV2 原始采集帧自检（不参与同源主表排名）\n\n| 原始采集时间/s | 深度分辨率 | 有效点数 | 闭合RMSE/px | 原相机系路面RMSE/m |\n|---|---|---:|---:|---:|\n'
    for row in prior['original_capture_self_checks']:
        plane=row['road_plane'];appendix+=f'| {row["original_timestamp_s"]:.6f} | {row["depth_shape"][1]}×{row["depth_shape"][0]} | {row["points"]} | {row["reprojection_rmse_px"]:.2e} | {plane["rmse_all_m"]:.4f} |\n'
    appendix+='\n此附表只在原始采集相机坐标下计算，ROI原点是原相机rig而非闭环自车，且参与者内容不同；这些路面残差不得与主表直接排名。\n\n| 闭环帧 | 同时间原始帧相机平移差/m | 旋转差/rad | 原始时间偏差/s |\n|---|---:|---:|---:|\n'
    for row in prior['alignment']:
        a=row['time_corresponding_pose'];appendix+=f'| {row["frame"]} | {a["translation_m"]:.6f} | {a["rotation_rad"]:.6f} | {row["timestamp_difference_s"]:.8f} |\n'
    body+=appendix
    mechanisms=[dict(dimension='输出模态',original='RGB/深度/语义图像空间输出，另有场景点云',ours='同一原生深度校准反投影的带契约米制点云'),dict(dimension='同步坐标',original='infos执行前与data同行执行后；无本节反投影闭合核验',ours='执行前状态、时间戳、标定及版本配对与闭合验证'),dict(dimension='参与者',original='按步更新预设框的XY碰撞判定，另有背景点云碰撞',ours='三维底中心OBB同射线入射面/框内点与占比'),dict(dimension='路面',original='渲染2D语义类别，另有道路背景几何机制',ours='语义空间ROI全点平面拟合残差')]
    write_csv(out.parent/'table_4_1_mechanisms.csv',mechanisms)
    # Escape absolute-value vertical bars in Markdown headers/cells.
    body=body.replace('中位|Δd|','绝对残差中位数')
    (out.parent/'section_4_1_draft.md').write_text(body);(out.parent/'hugsim_vs_lidargs_summary.md').write_text(body)
    import shutil
    shutil.copy2(out.parent/'table_4_2_ablation.csv',out.parent/'hugsim_vs_lidargs_summary.csv')
    (out.parent/'table_4_2_ablation.md').write_text(table.replace('中位|Δd|','绝对残差中位数'))
    print(json.dumps({'report':'completed','paired_baseline_B_frames':0,'table':str(out.parent/'table_4_2_ablation.csv'),'no_three_way_accuracy_superiority_claim':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','export','audit','plot','report','pending_report']);p.add_argument('--output',type=Path,default=DEFAULT)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);globals()[a.stage](a.output.resolve())
