#!/usr/bin/env python3
"""Read-only asset audit and isolated forward-render experiment for Section 4.3.

audit/check/build run on CPU. render requires CUDA and never invokes a driving
model, optimizer, image repair network, or an independent LiDAR rasterizer.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from integrations._shared.paths import expand_paths, portable_path

DEFAULT=ROOT/'paper_assets_export/section_4_3_editing'
MULTI=ROOT/'outputs/paper_ablation_suite/exp2_multiscene_v1'
OLD=ROOT/'outputs/paper_ablation_suite/exp2_no_roi_ready'
SCENES=[551,552,621,31]
OPS=['remove','cutin','smpl','recolor','lighting_fog','compound']
LAYERS=['Background','RoadNodes','RigidNodes','SMPLNodes','DeformableNodes','TrafficLightNodes']
COLORS=np.array([[105,117,130],[190,177,142],[225,95,71],[54,178,133],[114,125,218],[243,189,72]],dtype=np.uint8)

def existing_path(p):
    p=Path(p)
    if p.exists():return p
    prefix=ROOT/'integrations/chain-repair'
    if p.is_relative_to(prefix):
        archived=ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair'/p.relative_to(prefix)
        if archived.exists():return archived
    return Path(portable_path(p))
def resolved_values(v):
    if isinstance(v,dict):return {k:resolved_values(x) for k,x in v.items()}
    if isinstance(v,list):return [resolved_values(x) for x in v]
    if isinstance(v,str):
        # Existing absolute assets are authoritative; portable aliases are a
        # fallback, not permission to discard a valid mounted scene551 path.
        if v.startswith('/') and Path(v).exists():return v
        v=expand_paths(v)
        if v.startswith('/'):return str(existing_path(v))
    return v
def read(p):return resolved_values(json.loads(existing_path(p).read_text()))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def asset(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def load_module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def csvout(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def checkpoint(scene):
    manifest=OLD/'resolved_inputs/scene_manifest.json' if scene==551 else MULTI/f'scene{scene}/inputs/scene_manifest.json'
    s=read(read(manifest)['source_report'])
    return manifest,s
def sources():
    return dict(native_renderer='code/HUGSIM/gaussian_renderer/__init__.py',
        native_object='code/HUGSIM/scene/obj_model.py',
        renderer='integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/models/trainers/scene_graph.py',
        rigid='integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/models/nodes/rigid.py',
        smpl='integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/models/nodes/smpl.py',
        light='integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/models/modules.py',
        native_edit='integrations/chain-repair/phase26/bridge/framework_backend/native_edit.py',
        signal='integrations/chain-repair/phase26/bridge/framework_backend/traffic_lights.py',
        depth_points='integrations/scene-platform/optional_sensors.py',
        sensor_isolation='integrations/scene-platform/sensor_packets.py',
        independent_lidar_code='integrations/sr-origin-main/lidargs/train.py')

def scene_rows(scene):
    if scene==551:
        plan=read(OLD/'plan.json');raw=read(Path(plan['source'])/'render/manifest.json')['rows']
    else:raw=read(MULTI/f'scene{scene}/render/rows.json')
    return sorted([r for r in raw if r['kind']=='original' and r['split']=='eval' and r['camera_id']==0],key=lambda r:r['source_frame'])

def audit(out):
    import torch
    records=[]
    for scene in SCENES:
        manifest,source=checkpoint(scene);rows=scene_rows(scene)
        ck=Path(source['checkpoint']);native=Path(source['data_dir'])
        missing=[str(p) for p in [ck,Path(source['source_config']),native/'intrinsics/0.txt',native/'extrinsics/0.txt'] if not p.is_file()]
        info=dict(scene=scene,manifest=str(manifest),source=source,missing_paths=missing,test_frames=[r['source_frame'] for r in rows],camera_id=0)
        if ck.is_file():
            state=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
            info['checkpoint']=asset(ck);info['nodes']={}
            for name,value in state['models'].items():
                entry=dict(keys=list(value))
                if name=='Background':
                    import torch.nn.functional as F
                    entry['gaussian_count']=int(value['_means'].shape[0]);entry['material_parameters']={}
                    for field in ['_normals','_roughness','_metallic','_asg_amplitude','_asg_dir','_asg_sharpness']:
                        if field not in value:continue
                        v=value[field].float()
                        activated=F.normalize(v,dim=-1) if field in ['_normals','_asg_dir'] else v.sigmoid()
                        entry['material_parameters'][field]=dict(shape=list(v.shape),finite=bool(v.isfinite().all()),
                            activated_min=float(activated.min()),activated_max=float(activated.max()),activated_mean=float(activated.mean()),activated_std=float(activated.std()),
                            used_by_current_compute_pbr_color=field in ['_normals','_roughness','_asg_amplitude','_asg_dir'])
                if 'instances_fv' in value:
                    fv=value['instances_fv'];entry.update(instances=int(fv.shape[1]),time_steps=int(fv.shape[0]),
                        visible_counts_at_test_frames={str(r['source_frame']):int(fv[r['source_frame']].sum()) for r in rows})
                if 'smpl_qauts' in value:entry['joint_quaternion_shape']=list(value['smpl_qauts'].shape)
                info['nodes'][name]=entry
            del state
        if len(rows)!=12:raise ValueError(f'Scene {scene}: expected exactly 12 held-out front frames, got {len(rows)}')
        records.append(info)
    code=[dict(role=k,exists=(ROOT/p).is_file(),**(asset(ROOT/p) if (ROOT/p).is_file() else dict(path=str(ROOT/p)))) for k,p in sources().items()]
    inventory=read(ROOT/'outputs/paper_ablation_suite/lightweight_exp3_and_sync/operator_inventory.json')
    for r in inventory:
        for key in ['image','comparison_image']:
            p=Path(r[key]['path']);r[key]['verified_current_file']=p.is_file() and sha(p)==r[key]['sha256']
    protocol=dict(schema='section43_forward_edit_v2',frames_per_scene=12,scenes=SCENES,operators=OPS,
        source_weights='existing parent PBR scene checkpoint; no training or distilled color substitution',camera='CAM_FRONT / camera_id=0',
        frame_split='12 archived original-camera eval timestamps per scene; parent reconstruction may have trained on them',
        rigid_motion='scripted lateral root trajectory offset, smoothstep over 2 seconds; not reactive adversarial policy',
        smpl_motion='root offset plus SAME-identity nearby valid source joint pose (phase shift); not generated gait',
        recolor='target RigidNodes instance SH DC += [0.6,-0.3,-0.3]',
        illumination='pre-raster GlobalLighting SH gain [0.45,0.36,0.30], Sky gain [0.45,0.42,0.55]; frozen Affine retained',
        fog='post-raster atmospheric scattering on fresh float RGB using expected camera-Z converted to ray length; beta=0.035/m, A=[0.65,0.69,0.74], sky path=80m',
        physical_boundary='fog is depth-conditioned image formation, not a 3D Gaussian weather particle model or learned dusk transfer',
        depth='gsplat RGB+ED expected camera-Z in metres, not LiDAR and not first-surface ground truth',
        semantic='visible alpha-composited node-class contributions; no instance-ID or GT semantic accuracy claim',
        non_target='static visible alpha>0.8 both arms, original/edited actor OBB projections union +12px dilation; no RGB-difference mask',
        global_edits='non-target invariance not applicable to lighting_fog/compound because global appearance intentionally changes',
        depth_opacity='support IoU: abs(delta expected-Z)>max(0.25m,0.01*Z0) vs abs(delta edited-class visible-alpha)>0.1; recolor/global weather not applicable',
        boundary='fraction of edited-class alpha boundary within 2px of >0.5m depth jump; not assumed 100%',
        timing='CUDA-synchronized wall-clock forward only; warmup=2, repeats=5; export RGB-D/layers separately; I/O excluded; edit apply cost separate',
        collision='render diagnostic only; no planner, collision-system, simulator or controller update/claim',
        physical_checks='local RoadNodes plane contact + projected visibility + OBB separation; skip unsupported instances; report denominator',
        online_pointcloud=False,decision_model_invoked=False,training_executed=False)
    write(out/'asset_audit.json',dict(environment=dict(python=sys.executable,torch=torch.__version__,cuda_available=torch.cuda.is_available(),device_count=torch.cuda.device_count()),scenes=records,code=code,archived_operator_pairs=inventory))
    coverage=[]
    for r in records:
        coverage.append(dict(scene=r['scene'],test_frames=','.join(map(str,r['test_frames'])),
            **{name+'_instances':r.get('nodes',{}).get(name,{}).get('instances',0) for name in ['RigidNodes','SMPLNodes','DeformableNodes','TrafficLightNodes']},
            native_smpl_valid_times=sum(v>0 for v in r.get('nodes',{}).get('SMPLNodes',{}).get('visible_counts_at_test_frames',{}).values())))
    csvout(out/'native_node_coverage.csv',coverage)
    material_rows=[dict(scene=r['scene'],field=k,**v,source_checkpoint=r['source']['checkpoint']) for r in records for k,v in r.get('nodes',{}).get('Background',{}).get('material_parameters',{}).items()]
    csvout(out/'material_parameter_audit.csv',material_rows)
    runtime_pins=[r for r in code if r['exists']]
    for r in records:
        runtime_pins.append(asset(r['source']['source_config']))
        for kind in ['intrinsics','extrinsics']:
            for camera in [0,1,2]:runtime_pins.append(asset(Path(r['source']['data_dir'])/kind/f'{camera}.txt'))
    planned=dict(protocol=protocol,scene_inputs=[dict(scene=r['scene'],source=r['source'],checkpoint=r.get('checkpoint'),manifest=r['manifest'],frames=r['test_frames']) for r in records],runtime_pins=runtime_pins,script=asset(__file__))
    if (out/'plan.json').exists() and read(out/'plan.json')!=planned and list(out.glob('scene*/*/original/receipt.json')):
        raise ValueError('Frozen plan with real renders differs; use --output with a new directory')
    write(out/'plan.json',planned)
    capabilities(out)
    preview(out,records,inventory)
    return planned

def capabilities(out):
    src=sources()
    rows=[
        ('Scene layers','background / ground / rigid vehicles','Background, Road, Rigid, SMPL, Deformable, TrafficLight','renderer'),
        ('Rigid placement / removal / insertion','rigid object model and external vehicles already supported','native tensor editing and managed external assets','native_edit'),
        ('Articulated pedestrian joints','no SMPL node API found in inspected object model; not a proof of universal absence','SMPL root + 23 joint quaternions, source-phase reuse','smpl'),
        ('Independent appearance / traffic node','object SH representation exists; avoid claiming no appearance edits','per-instance SH DC; independent traffic-light node API','signal'),
        ('Global lighting / depth-conditioned weather','exposure compensation exists; no matching weather preset API found in inspected renderer','GlobalLighting/Sky hooks + fresh-depth atmospheric transfer','light'),
        ('Operator composition','rigid scene composition exists','scoped heterogeneous tensor edits with exact restore receipts','native_edit'),
        ('Depth / semantic output','native renderer already outputs depth and learned semantic features','expected metric Z + explicit node-class alpha audit; not new LiDAR model','native_renderer'),
        ('Optional pointcloud / visual isolation','not evaluated in this experiment','depth unprojection side channel; controller not invoked','sensor_isolation')]
    output=[dict(dimension=d,hugsim_inspected_source=b,ours_implementation=o,source=str(ROOT/src[s]),status='code audit; render validation pending' if s!='native_renderer' else 'both have depth; no exclusive capability claim') for d,b,o,s in rows]
    csvout(out/'table4_5_capability_comparison.csv',output)
    (out/'table4_5_capability_comparison.md').write_text('| Dimension | HUGSIM source paradigm | This platform |\n|---|---|---|\n'+''.join(f'| {d} | {b} | {o} |\n' for d,b,o,_ in rows)+'\nScope: local source inspection, not a matched quality/speed benchmark; local HUGSIM checkout may contain downstream changes.\n')
    comparison=[
        ('场景分解','静态背景、地面、刚体车辆','Background/RoadNodes/RigidNodes/SMPLNodes/DeformableNodes/TrafficLightNodes','异构主体分别选择、编辑与剥离', ['code/HUGSIM/scene/__init__.py',src['renderer']]),
        ('动态表示','物体局部高斯、根位姿与单轮运动学约束','刚体根位姿；SMPL根位姿与23个关节四元数；非刚体deform_network','关节相位与主体位置独立编排', ['code/HUGSIM/utils/dynamic_utils.py',src['smpl']]),
        ('外观表示','SH颜色与相机曝光补偿','背景材质参数+GlobalLighting/Sky/Affine；其余节点SH；当前简化PBR着色不读取_metallic/_asg_sharpness','照明响应与实例SH颜色控制；不宣称完整物理材质反演',['code/HUGSIM/scene/gaussian_model.py','integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/models/gaussians/vanilla.py']),
        ('几何约束','多平面地面正则、车辆运动约束','现有父配置含LiDAR初始化、0.01*DepthLoss与路面损失','为编辑提供既有几何底座；不以配置证明几何更准确',['code/HUGSIM/train.py','code/HUGSIM/train_ground.py','integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/models/trainers/base.py']),
        ('新视角增强','重建几何与地面正则缓解外推畸变','另接冻结DiFix伪目标、ROI中性化、静态背景/路面颜色蒸馏','离线外观修补；不会修正冻结的几何',['code/HUGSIM/train.py','integrations/novel-view-swap-distillation/workflow.py']),
        ('输出通道','RGB、深度、语义特征等；深度不是本文独有','RGB、期望米制相机Z深度、显式节点类别贡献；可选点云审计旁路','同相机同时间节点/深度审计；不冒充在线LiDAR光栅化',[src['native_renderer'],src['renderer'],src['depth_points']]),
        ('解锁的编辑能力','已有刚体对象编辑与外部车模组合','统一刚体、关节、非刚体/交通节点、外观与深度条件环境操作','统一异构控制接口及组合/复位审计；质量/速度优势需另行实测',[src['native_object'],src['native_edit'],src['smpl'],src['signal']])]
    rows2=[dict(dimension=d,hugsim=h,ours=o,editable_capability=e,evidence_files=json.dumps([str(ROOT/p) for p in paths],ensure_ascii=False),evidence_scope='source/parameter audit; same 3DGS primitive, different node parameterization and shading; no matched HUGSIM quality or speed result') for d,h,o,e,paths in comparison]
    csvout(out/'table4_5_reconstruction_and_editing_comparison.csv',rows2)
    (out/'table4_5_reconstruction_and_editing_comparison.md').write_text('| 维度 | HUGSIM | 本平台当前实现 | 可控性联系 |\n|---|---|---|---|\n'+''.join(f'| {d} | {h} | {o} | {e} |\n' for d,h,o,e,_ in comparison))

def preview(out,records,inventory):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=[]
    for s in records:
        for r in scene_rows(s['scene'])[::4]:
            p=r.get('before_path') or r.get('before',{}).get('path')
            if p and Path(p).is_file():panels.append((str(p),f'Scene {s["scene"]} / frame {r["source_frame"]} / original replay'))
    for r in inventory:
        # Exclude the archived image-to-image rain branch: not a 3DGS weather render.
        if r['title']=='Weather':continue
        if r['image']['verified_current_file']:panels.append((r['image']['path'],'ARCHIVED: '+r['title']))
    n=math.ceil(len(panels)/3);fig,axes=plt.subplots(n,3,figsize=(15,n*3.6),squeeze=False)
    for ax in axes.flat:ax.axis('off')
    for ax,(p,t) in zip(axes.flat,panels):ax.imshow(Image.open(p));ax.set_title(t,fontsize=10)
    fig.tight_layout();fig.savefig(out/'candidates_preview.png',dpi=160);plt.close(fig)
    shutil.copyfile(out/'candidates_preview.png',out/'candidates_contact_sheet.png')
    write(out/'preview_provenance.json',[dict(title=t,**asset(p)) for p,t in panels])

def project_box(center,size,quat,c2w,K,height,width):
    from scipy.spatial.transform import Rotation
    q=np.asarray(quat,dtype=float);q=q/np.linalg.norm(q)
    q_flat=np.asarray(q,dtype=float).reshape(-1)[:4];R=Rotation.from_quat(q_flat[[1,2,3,0]]).as_matrix()
    signs=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])
    xyz=signs*np.asarray(size)/2@R.T+center
    cam=(xyz-c2w[:3,3])@c2w[:3,:3];valid=cam[:,2]>.1
    if not valid.any():return None
    uv=cam[valid]@K.T;uv=uv[:,:2]/uv[:,2:]
    lo=np.maximum(np.floor(uv.min(0)),[0,0]).astype(int);hi=np.minimum(np.ceil(uv.max(0)),[width,height]).astype(int)
    return [int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1])] if np.all(hi>lo) else None

def quat_rotation(q):
    from scipy.spatial.transform import Rotation
    q=np.asarray(q,dtype=float).reshape(-1)[:4];return Rotation.from_quat(q[[1,2,3,0]]).as_matrix()

def obb_overlap(a,b,margin=.15):
    # Ground-plane separating-axis test; full vertical intervals must also overlap.
    ca,sa,qa=a;cb,sb,qb=b
    if abs(ca[2]-cb[2])>(sa[2]+sb[2])/2:return False
    A=quat_rotation(qa)[:2,:2];B=quat_rotation(qb)[:2,:2]
    for axis in [A[:,0],A[:,1],B[:,0],B[:,1]]:
        axis=axis/max(np.linalg.norm(axis),1e-8)
        ra=sum(abs(axis@A[:,j])*sa[j]/2 for j in range(2));rb=sum(abs(axis@B[:,j])*sb[j]/2 for j in range(2))
        if abs(axis@(ca[:2]-cb[:2]))>=ra+rb+margin:return False
    return True

def choose_instance(model,frame,c2w,K,h,w):
    if model is None or not hasattr(model,'instances_fv'):return None
    candidates=[]
    for idx in np.flatnonzero(model.instances_fv[frame].detach().cpu().numpy()):
        c=model.instances_trans[frame,idx].detach().cpu().numpy();q=model.instances_quats[frame,idx].detach().cpu().numpy();s=model.instances_size[idx].detach().cpu().numpy()
        box=project_box(c,s,q,c2w,K,h,w)
        if box and (box[2]-box[0])*(box[3]-box[1])>=64:
            candidates.append(((box[2]-box[0])*(box[3]-box[1]),int(idx)))
    return max(candidates)[1] if candidates else None

class ForwardScene:
    """Reuse the frozen framework forward path; no edits to shared model files."""
    def __init__(self,scene,source,out):
        import torch
        from omegaconf import OmegaConf
        self.torch=torch;self.scene=scene;self.source=source
        bundle=ROOT/'integrations/chain-repair/phase26/corridor_scene_v4'
        sys.path[:0]=[str(bundle/'framework_repo'),str(ROOT/'code/HUGSIM'),str(ROOT/'integrations/novel-view-distillation')]
        # Reuse installed nvdiffrast artifacts without building inside archived experiments.
        from integrations._shared.paths import Path as LegacyPath
        fix=LegacyPath(ROOT/'integrations/chain-repair/phase26/bridge/env_fix')
        build=fix/'nvdiffrast_build_src'
        sys.path[:0]=[str(build),*[str(p) for p in (build/'build').glob('lib.linux-*')],str(fix/'nvdiffrast_meta')]
        from datasets.driving_dataset_novel_view import DrivingDatasetNovelView
        from models.trainers.scene_graph import MultiTrainer
        from framework import align_trainer_device
        cfg=OmegaConf.load(source['source_config']);cfg.data.data_root=str(Path(source['data_dir']).parent);cfg.data.scene_idx=scene
        cfg.data.lidar_source.load_lidar=False
        self.dataset=DrivingDatasetNovelView(cfg.data)
        if self.dataset.lidar_source is not None:raise RuntimeError('Unexpected LiDAR loader')
        self.cameras=self.dataset.load_specified_cameras([0,1,2],[2,2,2])
        self.trainer=MultiTrainer(**cfg.trainer,num_timesteps=self.dataset.num_img_timesteps,model_config=cfg.model,
            num_full_images=len(self.dataset.train_indices+self.dataset.test_indices),test_set_indices=self.dataset.test_timesteps,
            scene_aabb=self.dataset.get_aabb().reshape(2,3),device=torch.device('cuda'))
        # Existing canonical NPZ conversion avoids legacy chumpy pickle dependency.
        import models.human_body as human
        from third_party.smplx.smplx.utils import Struct
        tools=LegacyPath(ROOT/'integrations/chain-repair/phase26/bridge/smpl_tools')
        npz=tools/'resources/smpl_neutral/SMPL_NEUTRAL.npz';converter=load_module('_section43_smpl',tools/'convert_smpl_pkl_to_npz.py')
        with np.load(npz,allow_pickle=False) as z:body=converter.unpack_from_npz(z)
        from unittest.mock import patch
        original=human.SMPLLayer
        def layer(*args,**kw):return original(*args,**dict(kw,model_path=None,data_struct=Struct(**body)))
        with patch.object(human,'SMPLLayer',layer):self.trainer.resume_from_checkpoint(source['checkpoint'],load_only_model=True)
        align_trainer_device(self.trainer,torch.device('cuda'));self.trainer.set_eval()
        for model in self.trainer.models.values():
            for p in model.parameters():p.requires_grad_(False)
        self.trainer.render_each_class=False
        self.baseline={}
        for name in ['RigidNodes','SMPLNodes','DeformableNodes']:
            model=self.trainer.models.get(name)
            if model is not None:
                for field in ['instances_trans','instances_quats','instances_fv','smpl_qauts']:
                    if hasattr(model,field):self.baseline[name,field]=getattr(model,field).detach().clone()
        self.features=None;self.hooks=[];self.fog=False
        self.original_render=self.trainer.render_gaussians
        def capture(gs,cam,**kwargs):
            self.capture=(gs,cam,dict(kwargs),self.trainer.pts_labels.detach().clone())
            result=self.original_render(gs,cam,**kwargs);self.native_render_fn=result[1]
            return result
        self.trainer.render_gaussians=capture

    def reset(self):
        with self.torch.no_grad():
            for (name,field),v in self.baseline.items():getattr(self.trainer.models[name],field).copy_(v)
            if self.features is not None:
                model,mask,value=self.features;model._features_dc[mask]=value;self.features=None
        for hook in self.hooks:hook.remove()
        self.hooks=[];self.fog=False

    def frame(self,frame):
        camera=self.cameras[0];c2w=camera.cam_to_worlds[frame].to('cuda',dtype=self.torch.float32)
        d=self.dataset.pixel_source._build_online_render_data(dataset_type=self.dataset.type,traj=c2w[None],camera_data=camera,frame_id=frame)[0]
        K=d['cam_infos']['intrinsics'].detach().cpu().numpy() if 'intrinsics' in d['cam_infos'] else camera.intrinsics[frame].detach().cpu().numpy()
        return d,c2w.detach().cpu().numpy(),K

    def forward(self,data):
        outputs,_=self.trainer(image_infos=data['image_infos'],camera_infos=data['cam_infos'],novel_view=True,render_only=True,freeze_road=False)
        if self.fog:
            rgb=outputs['rgb'];D=outputs['depth'].squeeze(-1);gs,cam,kw,labels=self.capture
            h,w=D.shape;yy,xx=self.torch.meshgrid(self.torch.arange(h,device=D.device)+.5,self.torch.arange(w,device=D.device)+.5,indexing='ij')
            K=cam.Ks;direction=self.torch.stack([xx,yy,self.torch.ones_like(xx)],-1)@self.torch.linalg.inv(K).T
            path=D*direction.norm(dim=-1);path=self.torch.where(outputs['opacity'].squeeze(-1)>.5,path,path.new_tensor(80.))
            T=self.torch.exp(-.035*path.clamp_min(0))[...,None];outputs['rgb']=rgb*T+rgb.new_tensor([.65,.69,.74])*(1-T)
        return outputs

    def raster_colors(self,colors):
        """Replace per-Gaussian attributes only; preserve geometry/opacity/camera."""
        from gsplat import rasterization
        gs,cam,kw,labels=self.capture;t=self.torch
        scores,alpha,_=rasterization(means=gs.means,quats=gs.quats,scales=gs.scales,opacities=gs.opacities.squeeze(),colors=colors,
            viewmats=t.linalg.inv(cam.camtoworlds)[None],Ks=cam.Ks[None],width=cam.W,height=cam.H,
            packed=self.trainer.render_cfg.packed,absgrad=False,sparse_grad=False,
            rasterize_mode='antialiased' if self.trainer.render_cfg.antialiased else 'classic',
            near_plane=kw['near_plane'],far_plane=kw['far_plane'],radius_clip=kw.get('radius_clip',0.),render_mode='RGB')
        return scores[0],alpha[0].squeeze(-1)

    def cues(self,outputs):
        # Joint compositing preserves inter-class occlusion, unlike isolated masks.
        gs,cam,kw,labels=self.capture;t=self.torch
        colors=t.stack([(labels==self.trainer.gaussian_classes.get(n,-999)).float() for n in LAYERS],-1)
        scores,alpha=self.raster_colors(colors)
        # This is a numerical same-camera render contract, not independent geometry accuracy.
        discrepancy=float((alpha-outputs['opacity'].squeeze(-1)).abs().max())
        if discrepancy>1e-4:raise ValueError(f'Class-alpha / RGB raster contract mismatch: {discrepancy}')
        return scores.detach().cpu().numpy(),discrepancy

    def decomposition(self,data,folder,frame,c2w,K):
        """Native class renders and physical attributes of the SAME 3D Gaussians."""
        t=self.torch;folder.mkdir(parents=True,exist_ok=False)
        old=self.trainer.render_each_class;self.trainer.render_each_class=True
        try:
            output,_=self.trainer(image_infos=data['image_infos'],camera_infos=data['cam_infos'],novel_view=True,render_only=False,freeze_road=False)
        finally:self.trainer.render_each_class=old
        colors,sync=self.cues(output);base=numpy_outputs(output)
        save_packet(folder/'composite',base,colors,c2w,K,dict(scene=self.scene,frame_idx=frame,cam_id=0,operator='original_decomposition',alpha_contract_max_abs=sync))
        gs,cam,kw,labels=self.capture
        files={};raw={};raw_alpha={}
        def save(name,v):
            a=v.detach().float().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
            if a.ndim==2:a=np.repeat(a[...,None],3,-1)
            Image.fromarray((np.clip(a,0,1)*255).round().astype('uint8')).save(folder/(name+'.png'));files[name]=asset(folder/(name+'.png'))
        static_mask=((labels==self.trainer.gaussian_classes['Background'])|(labels==self.trainer.gaussian_classes['RoadNodes'])).float()
        for name,mask in [('static_environment',static_mask),('heterogeneous_foreground',1-static_mask)]:
            rgb,depth,alpha=self.native_render_fn(mask)
            save(name,self.trainer.affine_transformation(rgb,data['image_infos']));raw_alpha[name]=alpha.detach().cpu().numpy()
        for name in LAYERS:
            key=name+'_rgb'
            if key in output:
                save('isolated_'+name,output[key]);raw_alpha[name]=output[name+'_opacity'].detach().cpu().numpy()
        background=self.trainer.models['Background'];selected=labels==self.trainer.gaussian_classes['Background']
        keep=getattr(background,'filter_mask',t.ones(len(background._means),dtype=t.bool,device='cuda'))
        if int(selected.sum())!=int(keep.sum()):raise RuntimeError('Background attribute/Gaussian ordering mismatch')
        normal=t.nn.functional.normalize(background._normals,dim=-1)*.5+.5
        rough=background._roughness.sigmoid().expand(-1,3)
        asg=background._asg_amplitude.sigmoid().mean(1)
        metallic=background._metallic.sigmoid().expand(-1,3)
        weight=t.as_tensor(colors[...,0],device='cuda')[...,None]
        for name,value in [('world_normals',normal),('roughness',rough),('asg_amplitude',asg),('stored_metallic_NOT_USED',metallic)]:
            attributes=t.zeros((len(labels),3),device='cuda',dtype=gs.means.dtype);attributes[selected]=value[keep]
            projected,alpha=self.raster_colors(attributes)
            result=projected/weight.clamp_min(1e-8);valid=weight[...,0]>.05
            result=t.where(valid[...,None],result,t.ones_like(result));raw[name]=result.cpu().numpy();save(name,result)
            if float((alpha-output['opacity'].squeeze(-1)).abs().max())>1e-4:raise RuntimeError('Material attribute render changed opacity')
        np.savez_compressed(folder/'attributes_raw.npz',**raw,**{k+'_opacity':v for k,v in raw_alpha.items()})
        write(folder/'receipt.json',dict(scene=self.scene,frame_idx=frame,cam_id=0,files=files,raw=asset(folder/'attributes_raw.npz'),
            checkpoint=asset(self.source['checkpoint']),world_normal_encoding='normalize(_normals)*0.5+0.5',roughness_encoding='sigmoid(_roughness)',
            asg_encoding='mean over lobes of sigmoid(_asg_amplitude), RGB',metallic_encoding='sigmoid stored parameter; NOT read by current compute_pbr_color',
            projection='same gsplat Gaussians/covariances/opacity/camera, all-node occlusion; alpha-weighted Background attribute mean; white where Background contribution <=0.05',
            class_rendering='native render_each_class=True; isolated classes have other-node occlusion removed; joint layer map retains it',alpha_contract_max_abs=sync,
            geometry_modified=False,parameter_updates=False,training_executed=False))

    def ground_delta(self,old,new):
        road=self.trainer.models.get('RoadNodes')
        if road is None:raise ValueError('No RoadNodes contact reference')
        p=road._means.detach();d=((p[:,:2]-p.new_tensor(new[:2]))**2).sum(-1);k=min(128,len(p));idx=self.torch.topk(d,k,largest=False).indices
        xyz=p[idx].cpu().numpy();xyz=xyz[np.linalg.norm(xyz[:,:2]-new[:2],axis=1)<3.]
        if len(xyz)<16:raise ValueError('Insufficient local road Gaussian support')
        A=np.c_[xyz[:,:2]-new[:2],np.ones(len(xyz))];coef=np.linalg.lstsq(A,xyz[:,2],rcond=None)[0]
        residual=float(np.sqrt(np.mean((A@coef-xyz[:,2])**2)))
        if residual>.15 or np.linalg.norm(coef[:2])>.25:raise ValueError('Local road plane fails contact gate')
        dz=float(coef[:2]@(new[:2]-old[:2]));return dz,float(coef[2]),residual

    def boxes(self,frame):
        return [(name,int(i),model.instances_trans[frame,i].detach().cpu().numpy(),model.instances_size[i].detach().cpu().numpy(),model.instances_quats[frame,i].detach().cpu().numpy())
            for name,model in self.trainer.models.items() if name in ['RigidNodes','SMPLNodes','DeformableNodes'] and hasattr(model,'instances_fv')
            for i in np.flatnonzero(model.instances_fv[frame].detach().cpu().numpy())]

    def apply(self,op,frame,c2w,K,h,w):
        t=self.torch;meta=dict(operator=op,targets=[]);models=self.trainer.models
        with t.no_grad():
            for group in (['RigidNodes','SMPLNodes'] if op=='compound' else ['SMPLNodes'] if op=='smpl' else ['RigidNodes'] if op in ['remove','cutin','recolor'] else []):
                model=models.get(group);idx=choose_instance(model,frame,c2w,K,h,w)
                if idx is None:raise ValueError('No projected supported '+group+' instance at this timestamp')
                old=model.instances_trans[frame,idx].detach().cpu().numpy().copy();size=model.instances_size[idx].detach().cpu().numpy();q=model.instances_quats[frame,idx].detach().cpu().numpy()
                entry=dict(group=group,instance_id=idx,original_center_m=old.tolist())
                if op=='remove':model.instances_fv[:,idx]=False
                elif op=='recolor':
                    mask=model.point_ids.squeeze(-1)==idx;self.features=(model,mask,model._features_dc[mask].detach().clone());model._features_dc[mask]+=model._features_dc.new_tensor([.6,-.3,-.3])
                else:
                    camxyz=(old-c2w[:3,3])@c2w[:3,:3];side=-np.sign(camxyz[0]) or 1.
                    length=min(abs(float(camxyz[0])),1.2) if group=='RigidNodes' else .8
                    if length<.15:raise ValueError('Vehicle already on camera axis; no meaningful safe lateral cut-in')
                    delta=c2w[:3,0]*side*length;delta[2]=0;new=old+delta
                    dz,ground,plane_rmse=self.ground_delta(old,new);new[2]+=dz;delta[2]=dz
                    contact=float(new[2]-size[2]/2-ground)
                    if abs(contact)>.45:raise ValueError('Edited box bottom not within 0.45m local road contact gate: '+str(contact))
                    for name,j,c,s,qu in self.boxes(frame):
                        if name==group and j==idx:continue
                        if obb_overlap((new,size,q),(c,s,qu)):raise ValueError('Edited actor OBB overlaps '+name+':'+str(j))
                    # Conservative ego OBB at camera-referenced ego pose checked separately from camera centre.
                    ego=self.cameras[0].cam_to_worlds[frame].detach().cpu().numpy()@np.linalg.inv(np.asarray(self.cameras[0].cam_to_ego.cpu() if hasattr(self.cameras[0].cam_to_ego,'cpu') else self.cameras[0].cam_to_ego))
                    from scipy.spatial.transform import Rotation
                    eq=Rotation.from_matrix(ego[:3,:3]).as_quat()[[3,0,1,2]]
                    if obb_overlap((new,size,q),(ego[:3,3],np.array([4.8,2.,1.8]),eq)):raise ValueError('Edited actor overlaps conservative ego box')
                    ramp=t.arange(len(model.instances_trans),device='cuda',dtype=t.float32);ramp=((ramp-(frame-10))/20).clamp(0,1);ramp=ramp*ramp*(3-2*ramp)
                    model.instances_trans[:,idx]+=ramp[:,None]*model.instances_trans.new_tensor(delta*2)
                    entry.update(edited_center_m=model.instances_trans[frame,idx].cpu().tolist(),ground_contact_offset_m=contact,local_plane_rmse_m=plane_rmse,trajectory='smoothstep offset; only sampled pose audited, no whole-trajectory collision certification')
                    if group=='SMPLNodes':
                        choices=[f for f in [frame+3,frame-3,frame+1,frame-1] if 0<=f<len(model.instances_fv) and model.instances_fv[f,idx]]
                        phase=next((f for f in choices if not t.equal(model.smpl_qauts[f,idx],model.smpl_qauts[frame,idx])),None)
                        if phase is None:raise ValueError('No distinct same-identity valid source joint phase')
                        model.smpl_qauts[frame,idx].copy_(self.baseline[group,'smpl_qauts'][phase,idx]);entry.update(joint_phase_source=phase,joint_pose_changed=True)
                entry['edited_center_m']=model.instances_trans[frame,idx].cpu().tolist();meta['targets'].append(entry)
            if op in ['lighting_fog','compound']:
                for name,gain in [('GlobalLighting',[.45,.36,.30]),('Sky',[.45,.42,.55])]:
                    if name not in models:raise ValueError('Required illumination node missing: '+name)
                    self.hooks.append(models[name].register_forward_hook(lambda module,args,value,g=gain:value*value.new_tensor(g)))
                self.fog=True;meta.update(beta_per_m=.035,atmospheric_rgb=[.65,.69,.74])
        return meta

    def close(self):self.reset();self.trainer.render_gaussians=self.original_render

def pixel_metrics(a,b,mask):
    from skimage.metrics import structural_similarity
    if int(mask.sum())<64:return dict(non_target_pixels=int(mask.sum()),non_target_status='insufficient static support')
    delta=a.astype(float)-b.astype(float);mse=float((delta[mask]**2).mean());l1=float(np.abs(delta[mask]).mean())
    _,s=structural_similarity(a,b,data_range=1.,channel_axis=-1,full=True)
    # Exclude SSIM windows touching the removed target region / image boundary.
    from scipy.ndimage import binary_erosion
    interior=binary_erosion(mask,iterations=3,border_value=0)
    return dict(non_target_pixels=int(mask.sum()),non_target_status='measured',non_target_psnr_db=None if mse==0 else -10*math.log10(mse),
        non_target_psnr_infinite=mse==0,non_target_ssim=float(s.mean(-1)[interior].mean()) if interior.any() else None,non_target_l1=l1)

def compare(before,after,scores0,scores1,mask,op):
    from scipy.ndimage import binary_dilation,binary_erosion
    result=pixel_metrics(before['rgb'],after['rgb'],mask)
    groups=[2,3] if op=='compound' else [3] if op=='smpl' else [2]
    # Exact recolor depth invariance is useful but depth-change IoU is undefined.
    change=np.abs(after['depth']-before['depth']);result['depth_max_abs_change_m']=float(change.max())
    if op in ['remove','cutin','smpl','compound']:
        support=np.abs(scores1[...,groups]-scores0[...,groups]).max(-1)>.1
        depth=change>np.maximum(.25,.01*before['depth']);valid=(before['opacity']>.5)|(after['opacity']>.5)
        union=(support|depth)&valid
        result['depth_opacity_support_iou']=float(((support&depth)&valid).sum()/union.sum()) if union.any() else None
        fg=scores1[...,groups].sum(-1)>.5;edge=fg^binary_erosion(fg)
        jump=np.zeros_like(fg);z=after['depth'];jump[:,1:]|=np.abs(np.diff(z,axis=1))>.5;jump[1:]|=np.abs(np.diff(z,axis=0))>.5
        result['depth_jump_boundary_recall_2px']=float((edge&binary_dilation(jump,iterations=2)).sum()/edge.sum()) if edge.any() else None
    else:result['depth_opacity_status']='not applicable to color/global image-formation change; no forced IoU=1'
    if op in ['lighting_fog','compound']:
        for key in ['non_target_psnr_db','non_target_ssim','non_target_l1']:result[key]=None
        result['non_target_status']='not applicable: intentional global illumination/fog change'
    if op in ['recolor','lighting_fog']:result['depth_invariance_passed']=result['depth_max_abs_change_m']<=1e-5
    return result

def numpy_outputs(outputs):
    return {k:outputs[k].detach().float().cpu().numpy().squeeze() for k in ['rgb','depth','opacity']}
def save_packet(folder,outputs,scores,c2w,K,meta):
    folder.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.clip(outputs['rgb']*255,0,255).round().astype('uint8')).save(folder/'rgb.png')
    np.savez_compressed(folder/'cues.npz',**outputs,class_visible_alpha=scores,camera_to_world=c2w,K=K)
    # Fixed [0,80m] scale across Original/Edited, never separate min-max scaling.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    depth_rgb=(plt.get_cmap('magma')(np.clip(outputs['depth']/80,0,1))[...,:3]*255).astype('uint8')
    depth_rgb[(outputs['opacity']<.05)|~np.isfinite(outputs['depth'])|(outputs['depth']<=0)]=255
    Image.fromarray(depth_rgb).save(folder/'depth.png')
    labels=scores.argmax(-1);semantic=COLORS[labels];semantic[scores.max(-1)<.25]=[245,245,245]
    Image.fromarray(semantic).save(folder/'layers.png')
    write(folder/'receipt.json',dict(**meta,rgb=asset(folder/'rgb.png'),cues=asset(folder/'cues.npz'),depth_visualization='expected camera-Z, fixed 0..80m; white = opacity<0.05/nonpositive/nonfinite depth',layers=LAYERS,layer_palette=COLORS.tolist(),not_lidar=True))

def render(out,scene,limit=12):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: no forward render, timing or paper metric fabricated')
    if '4090' not in torch.cuda.get_device_name():raise RuntimeError('Frozen timing protocol requires RTX 4090; observed '+torch.cuda.get_device_name())
    plan=read(out/'plan.json')
    if plan['script']['sha256']!=sha(__file__):raise ValueError('Script changed after audit; use fresh output directory')
    for pin in plan['runtime_pins']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Frozen runtime input changed: '+pin['path'])
    info=next(r for r in plan['scene_inputs'] if r['scene']==scene)
    if sha(info['checkpoint']['path'])!=info['checkpoint']['sha256']:raise ValueError('Source checkpoint changed')
    # Inspect GPU occupancy without stopping or modifying any other job.
    physical=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    probe=subprocess.run(['nvidia-smi','-i',physical,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    if [x for x in probe.stdout.splitlines() if x.strip() and x.strip()!=str(os.getpid())]:raise RuntimeError('Selected GPU has existing compute jobs; choose an idle device')
    folder=out/f'scene{scene}';folder.mkdir(exist_ok=True)
    if list(folder.glob('*/original/receipt.json')):raise ValueError('Scene already has renders; use new output or another scene (no overwrite)')
    engine=ForwardScene(scene,info['source'],out);records=[];best_decomposition_score=-1.
    try:
        for frame in info['frames'][:limit]:
            engine.reset();data,c2w,K=engine.frame(frame)
            with torch.no_grad():
                def timed():
                    for _ in range(2):engine.forward(data)
                    samples=[]
                    for _ in range(5):
                        torch.cuda.synchronize();start=time.perf_counter();v=engine.forward(data);torch.cuda.synchronize();samples.append((time.perf_counter()-start)*1000)
                    return v,samples
                original,ms=timed()
                actual=engine.capture[1]
                if int(engine.trainer.cur_frame)!=frame or not np.allclose(actual.camtoworlds.cpu().numpy(),c2w,atol=1e-6,rtol=0) or not np.allclose(actual.Ks.cpu().numpy(),K,atol=1e-6,rtol=0):
                    raise RuntimeError('Scene time / effective camera calibration contract mismatch')
                torch.cuda.synchronize();cue_start=time.perf_counter();scores0,sync0=engine.cues(original);torch.cuda.synchronize();cue_ms=(time.perf_counter()-cue_start)*1000
                before=numpy_outputs(original);h,w=before['depth'].shape
                base_meta=dict(scene=scene,frame_idx=frame,cam_id=0,timestamp_s=frame/10,operator='original',forward_ms=ms,class_cue_export_ms=cue_ms,alpha_contract_max_abs=sync0,training_executed=False,decision_model_invoked=False,script_sha256=sha(__file__))
                frame_dir=folder/f'{frame:04d}';save_packet(frame_dir/'original',before,scores0,c2w,K,base_meta)
                # Export only increasingly rich original frames, outside timed forwards.
                presence=[int((scores0[...,j]>.15).sum()) for j in range(2,6)]
                richness=sum(n>=32 for n in presence)+min(presence[1]/2000,1)+min(presence[0]/20000,1)
                if richness>best_decomposition_score:
                    engine.decomposition(data,frame_dir/'decomposition',frame,c2w,K)
                    write(frame_dir/'decomposition/selection.json',dict(score=richness,foreground_pixel_counts=dict(zip(LAYERS[2:],presence))))
                    best_decomposition_score=richness
                original_boxes=engine.boxes(frame)
                for op in OPS:
                    engine.reset();target=frame_dir/op
                    try:
                        torch.cuda.synchronize();start=time.perf_counter();meta=engine.apply(op,frame,c2w,K,h,w);torch.cuda.synchronize();edit_ms=(time.perf_counter()-start)*1000
                        edited,times=timed();torch.cuda.synchronize();cue_start=time.perf_counter();scores1,sync=engine.cues(edited);torch.cuda.synchronize();cue_ms=(time.perf_counter()-cue_start)*1000
                        after=numpy_outputs(edited)
                        exclude=np.zeros((h,w),dtype=bool)
                        ids={(r['group'],r['instance_id']) for r in meta['targets']}
                        boxes=[]
                        for name,i,c,s,q in original_boxes+engine.boxes(frame):
                            if (name,i) in ids:
                                box=project_box(c,s,q,c2w,K,h,w)
                                if box:
                                    x0,y0,x1,y1=box;exclude[y0:y1,x0:x1]=True;boxes.append(box)
                        from scipy.ndimage import binary_dilation
                        exclude=binary_dilation(exclude,iterations=12)
                        static=(scores0[...,:2].sum(-1)>.8)&(scores1[...,:2].sum(-1)>.8)&~exclude
                        values=compare(before,after,scores0,scores1,static,op)
                        values['rgb_full_l1']=float(np.abs(after['rgb']-before['rgb']).mean())
                        if values['rgb_full_l1']<1e-7:raise ValueError('No measurable RGB effect after edit; not eligible for showcase')
                        rec=dict(scene=scene,frame_idx=frame,operator=op,status='measured',gpu=torch.cuda.get_device_name(),forward_ms_mean=float(np.mean(times)),forward_ms_std=float(np.std(times)),fps=1000/float(np.mean(times)),original_ms_mean=float(np.mean(ms)),overhead_percent=100*(np.mean(times)/np.mean(ms)-1),edit_apply_ms=edit_ms,class_cue_export_ms=cue_ms,alpha_contract_max_abs=sync,**values)
                        save_packet(target,after,scores1,c2w,K,dict(**meta,frame_idx=frame,scene=scene,cam_id=0,projected_target_boxes=boxes,forward_ms=times,metrics=rec,script_sha256=sha(__file__)))
                        np.save(target/'non_target_mask.npy',static)
                    except ValueError as exc:
                        target.mkdir(exist_ok=True);rec=dict(scene=scene,frame_idx=frame,operator=op,status='skipped_by_admission',reason=str(exc));write(target/'skip.json',rec)
                    finally:engine.reset()
                    records.append(rec);write(folder/'measurements.json',records)
                # Exact restoration is checked by a fresh forward, not just pointer identity.
                restored=engine.forward(data);reset_err=float(np.abs(numpy_outputs(restored)['rgb']-before['rgb']).max())
                write(frame_dir/'reset.json',dict(rgb_max_abs_error=reset_err,passed=reset_err<=1e-5))
                if reset_err>1e-5:raise RuntimeError('Reset forward mismatch')
                print(f'scene={scene} frame={frame}: rendered and reset',flush=True)
        write(folder/'completion.json',dict(scene=scene,completed_frames=info['frames'][:limit],requested_frames=info['frames'],full_12_frame_complete=limit==12,gpu=torch.cuda.get_device_name(),training_executed=False))
    finally:engine.close()

def build(out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[];pairs=[]
    for scene in SCENES:
        p=out/f'scene{scene}/measurements.json'
        actual=read(p) if p.exists() else []
        lookup={(r['frame_idx'],r['operator']):r for r in actual}
        for f in next(r for r in read(out/'plan.json')['scene_inputs'] if r['scene']==scene)['frames']:
            for op in OPS:
                r=lookup.get((f,op),dict(scene=scene,frame_idx=f,operator=op,status='pending_GPU',reason='not rendered by this experiment'))
                rows.append(r)
                if r['status']=='measured':pairs.append(r)
    # Absence of a valid native SMPL at a timestamp is already established by
    # the checkpoint, independent of CUDA. Never inject a person to hide it.
    audit_data=read(out/'asset_audit.json')
    for r in rows:
        scene_data=next(s for s in audit_data['scenes'] if s['scene']==r['scene'])
        valid_smpl=scene_data.get('nodes',{}).get('SMPLNodes',{}).get('visible_counts_at_test_frames',{}).get(str(r['frame_idx']))
        if r['status']=='pending_GPU' and r['operator'] in ['smpl','compound'] and valid_smpl==0:
            r.update(status='not_applicable_no_valid_smpl',reason='CPU checkpoint instances_fv: no valid native SMPL at this time')
        r.setdefault('cam_id',0)
        r.setdefault('source_checkpoint',scene_data['source']['checkpoint'])
        r.setdefault('measurement_file',str(out/f'scene{r["scene"]}/measurements.json') if r['status']=='measured' else str(out/'asset_audit.json'))
        for key in ['non_target_psnr_db','non_target_ssim','non_target_l1','depth_opacity_support_iou','depth_jump_boundary_recall_2px','forward_ms_mean','forward_ms_std','fps','original_ms_mean','overhead_percent','class_cue_export_ms','alpha_contract_max_abs']:
            r.setdefault(key,None)
    csvout(out/'table4_6_orthogonality_metrics.csv',rows)
    csvout(out/'table4_6_editing_orthogonality.csv',rows)
    summary=[]
    for op in OPS:
        values=[r for r in rows if r['operator']==op and r['status']=='measured'];pending=sum(r['operator']==op and r['status']=='pending_GPU' for r in rows)
        row=dict(operator=op,requested=48,measured=len(values),pending=pending,skipped=48-len(values)-pending)
        row['non_target_psnr_exact_identity_n']=sum(r.get('non_target_psnr_infinite',False) and r.get('non_target_status')=='measured' for r in values)
        for k in ['non_target_psnr_db','non_target_ssim','non_target_l1','depth_opacity_support_iou','depth_jump_boundary_recall_2px','forward_ms_mean','fps','original_ms_mean','overhead_percent','class_cue_export_ms','alpha_contract_max_abs']:
            v=[r[k] for r in values if r.get(k) is not None];row[k]=float(np.mean(v)) if v else None;row[k+'_n']=len(v)
        summary.append(row)
    csvout(out/'table4_6_summary.csv',summary)
    md='| Operator | Measured / 48 | Skipped | Pending | Non-target PSNR | SSIM | L1 | Support IoU | ms/frame |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    fmt=lambda v:'未测/不适用' if v is None else f'{v:.5g}'
    for r in summary:md+=f'| {r["operator"]} | {r["measured"]} | {r["skipped"]} | {r["pending"]} | '+ ' | '.join(fmt(r[k]) for k in ['non_target_psnr_db','non_target_ssim','non_target_l1','depth_opacity_support_iou','forward_ms_mean'])+' |\n'
    md+='\nPSNR means use finite per-frame values only; exact-identity (+infinity) counts are reported separately in table4_6_summary.csv. Structural non-applicability and geometric admission skips are retained, not counted as successful edits.\n'
    (out/'table4_6_orthogonality_metrics.md').write_text(md)
    (out/'table4_6_editing_orthogonality.md').write_text(md)
    # Publish formal figures only when independently generated, same-frame cue packets exist.
    selected=[];used=set()
    for op in ['cutin','smpl','recolor','lighting_fog']:
        candidates=[r for r in pairs if r['operator']==op]
        candidates.sort(key=lambda r:(r['scene'] in used,-len(read(out/f'scene{r["scene"]}/{r["frame_idx"]:04d}/{op}/receipt.json').get('projected_target_boxes',[])),r['scene'],r['frame_idx']))
        if candidates:selected.append(candidates[0]);used.add(candidates[0]['scene'])
    formal=False
    if len(selected)==4 and len(used)>=3:
        fig,axes=plt.subplots(4,2,figsize=(12,16),gridspec_kw=dict(wspace=.02,hspace=.15))
        for row,r in enumerate(selected):
            folder=out/f'scene{r["scene"]}/{r["frame_idx"]:04d}';meta=read(folder/r['operator']/'receipt.json')
            for col,arm in enumerate(['original',r['operator']]):
                ax=axes[row,col];ax.imshow(Image.open(folder/arm/'rgb.png'));ax.axis('off');ax.set_title(f'Scene {r["scene"]} / {r["frame_idx"]} · {"Original" if col==0 else r["operator"]}',fontsize=11)
                from matplotlib.patches import Rectangle
                for x0,y0,x1,y1 in meta.get('projected_target_boxes',[]):ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ls='--',lw=.8,ec='#d35442'))
        for ext in ['png','pdf']:fig.savefig(out/f'fig4_4_editing_diversity.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig);formal=True
    compound=[r for r in pairs if r['operator']=='compound']
    if compound:
        r=compound[0];folder=out/f'scene{r["scene"]}/{r["frame_idx"]:04d}'
        fig,axes=plt.subplots(2,3,figsize=(15,7.8),gridspec_kw=dict(wspace=.02,hspace=.07))
        for i,arm in enumerate(['original','compound']):
            for j,(file,title) in enumerate([('rgb','CAM_FRONT RGB'),('depth','Expected metric Z [0,80 m]'),('layers','Visible node-class layer map')]):
                axes[i,j].imshow(Image.open(folder/arm/(file+'.png')));axes[i,j].axis('off')
                if i==0:axes[i,j].set_title(title,fontsize=11)
            axes[i,0].text(-.02,.5,'Original' if i==0 else 'Compound edited',rotation=90,transform=axes[i,0].transAxes,ha='right',va='center')
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=COLORS[i]/255,label=n) for i,n in enumerate(LAYERS)],loc='lower center',ncol=6,fontsize=8)
        for ext in ['png','pdf']:fig.savefig(out/f'fig4_5_compound_sync.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    decomposition=decomposition_figure(out)
    write(out/'figure_status.json',dict(decomposition_published=decomposition is not None,decomposition_selected=decomposition,diversity_published=formal,compound_published=bool(compound),diversity_selected=selected,compound_selected=compound[:1],measured_operator_frames=len(pairs),requested_operator_frames=288,reason='Formal figures require real new paired forward packets; archived illustrations are candidates only'))
    narrative(out,summary,formal,bool(compound),decomposition)

def decomposition_figure(out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    options=[]
    for path in out.glob('scene*/*/decomposition/receipt.json'):
        r=read(path);selection=read(path.parent/'selection.json');options.append((selection['score'],r['scene']==621,r,path.parent))
    if not options:return None
    _,_,r,folder=max(options,key=lambda x:(x[0],x[1]))
    fig=plt.figure(figsize=(15,11));grid=fig.add_gridspec(3,3,wspace=.035,hspace=.16,left=.015,right=.995,bottom=.035,top=.965)
    panes=[('composite/rgb','(a) Composite RGB'),('static_environment','(b) Isolated static environment'),('heterogeneous_foreground','(c) Isolated heterogeneous foreground'),
        ('composite/layers','(d) Visible node-class layer map'),('composite/depth','(e) Expected metric Z [0,80 m]'),(None,'(f) Native isolated foreground nodes'),
        ('world_normals','(g) Background world normals'),('roughness','(h) Background roughness [0,1]'),('asg_amplitude','(i) Background ASG amplitude [0,1]')]
    for index,(name,title) in enumerate(panes):
        ax=fig.add_subplot(grid[index//3,index%3]);ax.axis('off');ax.set_title(title,fontsize=11,pad=5)
        if name is not None:ax.imshow(Image.open(folder/(name+'.png')))
        else:
            sub=grid[1,2].subgridspec(3,2,height_ratios=[.14,1,1],wspace=.03,hspace=.22)
            for j,group in enumerate(['RigidNodes','SMPLNodes','DeformableNodes','TrafficLightNodes']):
                p=folder/('isolated_'+group+'.png');small=fig.add_subplot(sub[j//2+1,j%2]);small.axis('off');small.set_title(group,fontsize=7,pad=1)
                if p.is_file():small.imshow(Image.open(p))
                else:small.text(.5,.5,'No rendered support',ha='center',va='center',fontsize=8)
    fig.text(.5,.01,f'Waymo scene {r["scene"]} · frame {r["frame_idx"]} · CAM_FRONT | same camera / scene state; isolated layers differ from visibility-composited class map',ha='center',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'fig4_3_reconstruction_decomposition.{ext}',dpi=300)
    plt.close(fig);return dict(scene=r['scene'],frame_idx=r['frame_idx'],cam_id=0,source_receipt=str(folder/'receipt.json'))

def parameter_probe(out,scene=621,frame=24):
    """Real checkpoint centre projection on CPU, explicitly NOT a GS raster render.

    This additional evidence can be generated without CUDA. It never fills the
    missing native forward panels or enters the editing quality/speed table.
    """
    import ast
    import torch
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _,source=checkpoint(scene);row=next(r for r in scene_rows(scene) if r['source_frame']==frame)
    rgb_path=row.get('before_path') or row.get('before',{}).get('path')
    if not rgb_path:raise ValueError('No archived same-pose RGB for parameter probe')
    rgb=np.asarray(Image.open(rgb_path).convert('RGB'));h,w=rgb.shape[:2]
    native=Path(source['data_dir']);native_image=native/'images'/f'{frame:03d}_0.jpg'
    nw,nh=Image.open(native_image).size;intr=np.loadtxt(native/'intrinsics/0.txt')
    K=np.array([[intr[0]*w/nw,0,intr[2]*w/nw],[0,intr[1]*h/nh,intr[3]*h/nh],[0,0,1.]])
    loader=ROOT/'integrations/chain-repair/phase26/corridor_scene_v4/framework_repo/datasets/waymo/waymo_sourceloader.py'
    tree=ast.parse(loader.read_text());expr=next(n.value.args[0] for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='OPENCV2DATASET' for x in n.targets))
    opencv=np.asarray(ast.literal_eval(expr),dtype=float)
    c2w=np.asarray(row['ego_to_world'])@np.loadtxt(native/'extrinsics/0.txt')@opencv
    state=torch.load(source['checkpoint'],map_location='cpu',mmap=True,weights_only=False)['models']['Background']
    means=state['_means'].numpy();cam=(means-c2w[:3,3])@c2w[:3,:3]
    good=np.isfinite(cam).all(-1)&(cam[:,2]>.1)&(state['_opacities'].sigmoid().numpy().reshape(-1)>.1)
    ids=np.flatnonzero(good);p=cam[ids]@K.T;uv=p[:,:2]/p[:,2:]
    xy=np.floor(uv).astype(int);valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);ids=ids[valid];xy=xy[valid]
    z=cam[ids,2];pix=xy[:,1]*w+xy[:,0];order=np.lexsort((z,pix));pix_sorted=pix[order]
    first=np.r_[True,pix_sorted[1:]!=pix_sorted[:-1]];selected=order[first];point_ids=ids[selected];pixels=pix[selected]
    norms=torch.nn.functional.normalize(state['_normals'],dim=-1).numpy()*.5+.5
    attributes=dict(world_normals=norms,roughness=np.repeat(state['_roughness'].sigmoid().numpy(),3,axis=1),asg_amplitude=state['_asg_amplitude'].sigmoid().mean(1).numpy())
    folder=out/f'parameter_probe_scene{scene}_{frame:04d}';folder.mkdir(exist_ok=True)
    panels=[]
    for key,value in attributes.items():
        arr=np.ones((h*w,3),dtype=np.float32);arr[pixels]=value[point_ids];arr=arr.reshape(h,w,3);panels.append(arr)
        Image.fromarray((np.clip(arr,0,1)*255).round().astype('uint8')).save(folder/(key+'.png'))
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),gridspec_kw=dict(wspace=.02,hspace=.13))
    for ax,array,title in zip(axes.flat,[rgb,*panels],['Archived 3DGS RGB (same pose)','World normals: Gaussian centre projection','Roughness: Gaussian centre projection','ASG amplitude: Gaussian centre projection']):
        ax.imshow(array);ax.axis('off');ax.set_title(title,fontsize=10)
    fig.text(.5,.02,f'Waymo {scene} / frame {frame} / CAM_FRONT | CPU parameter projection, not native Gaussian alpha compositing; white = no projected centre',ha='center',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(out/f'parameter_projection_probe.{ext}',dpi=300)
    plt.close(fig)
    np.savez_compressed(folder/'projection.npz',point_ids=point_ids,pixel_indices=pixels,K=K,camera_to_world=c2w)
    write(folder/'receipt.json',dict(scene=scene,frame_idx=frame,cam_id=0,checkpoint=asset(source['checkpoint']),archived_rgb=asset(rgb_path),
        loader=asset(loader),source_row_id=row['id'],calibration=[asset(native/'intrinsics/0.txt'),asset(native/'extrinsics/0.txt')],
        total_background_gaussians=len(means),in_frame_projected_gaussians=len(ids),occupied_center_pixels=len(point_ids),image_size=[w,h],
        projection='nearest centre Z-buffer, opacity>0.1, OpenCV convention from native loader, no splat covariance/alpha integration or hole filling',
        paper_editing_metrics=False,native_forward_render=False,training_executed=False,independent_material_truth=False))
    return read(folder/'receipt.json')

def narrative(out,summary,formal,compound,decomposition=None):
    count=sum(r['measured'] for r in summary)
    text='''## 4.3 异构场景图解耦重建与多维可控编辑验证

HUGSIM与本文平台均使用三维高斯作为基本场景表示。本文当前接入后端的差异在于节点组织、运动自由度与着色参数化，并非提出了不同于3DGS的新基本几何元。HUGSIM已具备背景/地面/刚体分解及车辆编辑；本文将可控单元扩展为背景、路面、刚体、SMPL、可变形体和交通灯六类节点。参数化人体关节和非刚体形变不再被简化为整个刚体框的统一搬移，因而能够经相应三维节点变换形成不同的渲染响应。这些能力来自接入的异构重建框架，本文平台工作是将其统一为可组合、可核验的操作接口。

背景使用由全局光照球谐系数、归一化法线、粗糙度和ASG方向/幅度构成的简化材质着色。它与纯SH直接颜色表示存在明确参数化差异，但不能等同于完整或唯一可辨识的物理材质反演。特别地，当前权重保存的_metallic及_asg_sharpness未被当前compute_pbr_color()读取；因此图4-3主图展示真正参与着色的法线、粗糙度和ASG幅度，而不是把存储的金属度解释为已生效的金属反射模型。现有父场景配置包含LiDAR初始化、0.01倍DepthLoss及路面约束；这些训练条件与运行时RGB/深度观测是不同阶段，不能仅凭配置说明其几何优于HUGSIM。

表4-5按场景分解、动态表示、外观表示、几何约束、新视角增强、输出通道和可编辑能力建立代码与参数对照。DiFix伪目标、ROI中性化和颜色蒸馏是重建后的增强链路，不是新的基本高斯表示；其效果与边界见4.2节。点云观测/空间审计作为旁路引用4.1节，本实验不调用独立LiDAR光栅化模型。

道路参与者、非刚体人体与环境外观具有不同的可控变量。本文将这些变量组织为独立场景节点，以共享相机标定与时间索引调用刚体位姿、SMPL根位姿及关节四元数、实例球谐颜色、全局照明和天空外观。所有主体编辑均作用于三维高斯节点，而非在导出图像上粘贴或抹除。雾天是独立的深度条件大气成像算子：使用同一次前向输出的期望相机Z深度转换为射线路径长度，再计算透射率与大气光。它不被表述为独立LiDAR建模或三维天气粒子仿真。

刚体切入采用脚本化平滑横向轨迹偏移；SMPL实验同时改变根位置与同一身份的有效源关节相位，展示与纯刚体搬移不同的参数化身体变化，而非宣称生成了新的自然步态。位移样本须通过局部路面接触、前视投影与包围盒分离检查；没有可见主体或安全放置位置时，记录未准入及原因，不以其他主体替代。

表4-5比较的是经本地源码审计的接口与表示能力。HUGSIM本身已有背景/地面/刚体分解、车辆编辑，以及深度和语义输出；本文不将这些能力记为独有创新。扩展点在于异构节点的统一控制、参数化人体及交通节点操作、深度条件环境成像和版本化复位核验。该结构比较不替代同场景质量或速度对照实验。

标准化协议覆盖Waymo 551、552、621和31，每场景固定12个前视时刻，共48帧，每帧尝试6种算子设置。非目标区域由原始及编辑后目标三维框投影的并集外扩12像素后，从两臂共同静态可见区中剔除得到，不依据RGB差分挑选“不变”像素。PSNR、SSIM和L1衡量其背景保持度。全局照明和复合含雾操作本就改变背景，因此该项记为不适用，不能用它们证明“零污染”。

同步性使用同组高斯、相机与时刻的期望米制深度及可见节点类别alpha贡献检查。类别图在全部高斯共同遮挡下重新栅格化节点类别编码；不把各类别独立渲染后的不透明度最大值误称为遮挡正确的实例真值。深度变化支持集与目标alpha变化支持集计算IoU，并统计目标边界与深度跃变的邻域匹配比例。二者描述渲染层间一致性，不等于独立真值几何准确率，也不预设为100%。

耗时统计分别记录普通RGB-D前向和附加类别层导出的开销，包含GPU同步、排除磁盘I/O；相同暖机与重复次数下报告均值、离散度及相对原始重放的开销。CPU或其他型号GPU不能冒充RTX 4090实测。未调用控制器、规划器、训练优化器或在线点云模型。
'''
    text+='\n权重审计显示，551与31各有一个SMPL身份，但在全部12个预留时刻中其有效标志均为零；这两场景的人体编辑及含人体复合项记为结构性不适用，而不是强行插入其他人物后计为通过。552与621具备有效原生SMPL节点，仍需通过前视投影与接触门禁。48个测试时刻均为4、9、14、19、24、29、34、39、44、49、54和59帧，覆盖源序列前6秒附近，不代表全部时间范围。\n'
    audited=read(out/'asset_audit.json')['scenes']
    text+='\n**权重表征实测。** 四个父权重的Background高斯数量分别为'+ '、'.join(f'{r["scene"]}：{r["nodes"]["Background"]["gaussian_count"]:,}' for r in audited)+'。'
    text+='激活后粗糙度均值分别为'+ '、'.join(f'{r["nodes"]["Background"]["material_parameters"]["_roughness"]["activated_mean"]:.4f}' for r in audited)+'。这些统计来自真实权重，并说明材质参数确实存在；它们不是材质物理准确率、图像质量或编辑正交性指标。'
    probe=out/'parameter_probe_scene621_0024/receipt.json'
    if probe.is_file():
        p=read(probe);text+=f'场景621第24帧的CPU参数投影有{p["in_frame_projected_gaussians"]:,}个背景高斯中心落入前视画面，覆盖{p["occupied_center_pixels"]:,}个像素。补充图仅展示原始参数的标定投影，不替代带协方差与alpha合成的正式分解渲染。'
    text+=f'\n\n**编辑与效率结果范围。** 当前已完成{count}/288个算子帧的GPU量化测量；缺失及结构性不适用样本按表4-6显式记录，不以历史不同配置图像回填。\n'
    if count==0:text+='\n当前节点CUDA不可用，表4-6数值尚待GPU实测；本节目前提供可复现方法与结构能力审计，不宣称已证实零额外耗时、零污染或完全对齐。\n'
    text+='\n**图4-3图注：** 同一相机与场景状态下的异构重建表征剖析。合成RGB、静态/异构前景剥离、可见节点类别层与期望米制深度共享三维高斯及标定；材质图通过替换每个背景高斯的属性颜色后使用相同几何和不透明度重新光栅化。各节点独立渲染有意移除其他节点遮挡，不能与联合遮挡类别图混用。法线按世界坐标映射至RGB，粗糙度和ASG幅度为当前着色激活值的投影，不是独立材质真值。\n'
    text+='\n**图4-4图注：** 不同Waymo场景中原始重放与刚体、SMPL关节相位/根位置、实例SH外观及照明/雾化编辑的配对结果。虚线框采用编辑前后三维目标框的二维投影；所有非目标节点参数保持不变，像素正交性由表4-6另行核验。\n'
    text+='\n**图4-5图注：** 同帧车辆脚本化切入、人体位置及源关节相位变换、照明/雾化组合编辑前后的RGB、期望米制深度与显式节点类别层。通道由同一场景版本与相机导出；同源同步不意味着深度边缘与语义边缘必然重合，后一关系以实测支持集IoU及边界匹配率描述。\n'
    (out/'section_4_3_draft.md').write_text(text)
    (out/'README.md').write_text('''# Section 4.3 editing experiment

Use `asset_audit.json` for exact source checkpoints, test frame indices, code hashes, node inventory and current CUDA status. `plan.json` freezes source checkpoint hashes and the protocol. Nothing writes into archived experiments. No independent LiDAR model is loaded: the cues are native 3DGS expected camera-Z and alpha-composited node classes.

```bash
source integrations/_shared/env.sh
"$HUGSIM_PYTHON" -B integrations/paper-figures/build_section43.py audit
"$HUGSIM_PYTHON" -B integrations/paper-figures/build_section43.py check
bash integrations/paper-figures/run_section43_gpu.sh 1
```

The runner refuses an occupied GPU and never stops other jobs. It injects the environment's `nvidia/cuda_nvrtc/lib` and uses an experiment-local extension cache. It runs one-frame smoke checks in separate subdirectories before the full four-scene sequence. Runs are fresh forward renders, not training or driving. Each operator admits only visible, supported targets; skipped samples retain their reasons and denominators. Inspect smoke receipts/images before interpreting the full results. `render --scene 551 --limit 1 --output <separate-output>` requires an `audit` in that output first.

`candidates_preview.png` contains archived scene replays and explicitly labeled archived operator examples. Archived image-to-image rain is excluded. This preview is not the requested 48-frame experiment or synchronized compound evidence. Formal figures are emitted only after matching new RGB-D/alpha packets exist; missing panels are not fabricated.

`table4_5_capability_comparison.csv/.md` is a scoped code audit. `table4_6_orthogonality_metrics.csv/.md` contains all 288 requested operator-frame statuses, and `table4_6_summary.csv` aggregates measured samples with explicit denominators. Identical pixels yield PSNR infinity, represented as a null numeric PSNR plus `non_target_psnr_infinite=true`, never an invented finite score. Timing includes CUDA-synchronized forward calls but excludes file I/O; multichannel cue export is additional work, not free. Node-class maps are not identity-level semantic GT. Fog intentionally changes global RGB and is not eligible for local background-invariance claims.

Only after GPU completion can the numerical-results paragraphs and final Fig. 4-3/4-4 captions be finalized. See `figure_status.json` for publication status and selected scene/frame IDs.
''')
    with (out/'README.md').open('a') as f:
        f.write('''
## Reconstruction decomposition extension (current deliverables)

- `fig4_3_reconstruction_decomposition.png/.pdf`: 3x3 native composite, static and heterogeneous foreground, visibility-aware node map, metric depth, four isolated foreground classes, world normals, roughness and active ASG amplitude. Generated only from native GPU forward packets. Detailed 2x2 foreground subpanels reuse native `render_each_class=True` outputs.
- `fig4_4_editing_diversity.png/.pdf`: original/edited single-operator matrix, at least three scenes.
- `fig4_5_compound_sync.png/.pdf`: same-frame compound RGB/depth/class-alpha comparison.
- `table4_5_reconstruction_and_editing_comparison.csv/.md`: seven-dimensional reconstruction/interface comparison with local source evidence. Both systems use 3DGS; this is not a claim of inventing a different geometric primitive.
- `table4_6_editing_orthogonality.csv`: all requested operator-frame statuses and actual metrics when available. Formal figures are absent until their genuine render packets exist.
- `material_parameter_audit.csv`: real checkpoint parameter shapes and activated-value statistics. `_metallic` and `_asg_sharpness` are stored but not read by the CURRENT simplified PBR color function. Main figure uses active ASG amplitude rather than falsely asserting metallic shading.
- `candidates_contact_sheet.png`: archived real render contact sheet, an alias of the preview; it is not new GPU evidence.

Additional CPU parameter-projection evidence (does not enter rendering/editing metrics):

```bash
source integrations/_shared/env.sh
"$HUGSIM_PYTHON" -B integrations/paper-figures/build_section43.py parameter-probe --scene 621 --frame 24
```

This creates `parameter_projection_probe.png/.pdf` and a provenance directory. It projects REAL checkpoint Gaussian centres/attributes using the native loader's camera convention, performs nearest-centre Z buffering, and leaves missing pixels white. It does not rasterize Gaussian covariances or alpha and is NOT substituted for the native forward decomposition figure. Normals/roughness/ASG are learned model attributes, not independently measured material truth.

The fixed timestamp set is 4,9,14,19,24,29,34,39,44,49,54,59 in all four scenes. Checkpoint `instances_fv` rules out native SMPL edits at all these times for 551 and 31; record structural non-applicability rather than injecting another person. The remaining cases still require projection/contact admission on GPU. Same-source rendering and matching alpha are synchronization contracts, not independent accuracy or 100% edge-coincidence guarantees. Global appearance changes do not satisfy local background-invariance assumptions.
''')

def check(out):
    import torch
    from scipy.spatial.transform import Rotation
    plan=read(out/'plan.json')
    # Explicit synthetic algebra tests, never included in the paper's scene metrics.
    c=np.array([0.,0.,10.]);s=np.array([2.,2.,2.]);q=np.array([1.,0.,0.,0.]);K=np.array([[100.,0,50],[0,100,50],[0,0,1.]])
    box=project_box(c,s,q,np.eye(4),K,100,100);assert box==[38,38,62,62]
    assert obb_overlap((c,s,q),(c+np.array([.5,0,0]),s,q))
    assert not obb_overlap((c,s,q),(c+np.array([5.,0,0]),s,q))
    D=np.array([1.,10.,50.]);T=np.exp(-.035*D);assert np.all(np.diff(T)<0)
    assert sum(len(r['frames']) for r in plan['scene_inputs'])==48
    for p in plan['scene_inputs']:
        if p.get('checkpoint') is None:raise FileNotFoundError('Missing checkpoint: '+p['source']['checkpoint'])
        if sha(p['checkpoint']['path'])!=p['checkpoint']['sha256']:raise ValueError('Checkpoint changed')
    image=np.ones((20,20,3),dtype=np.float32)*.4;metric=pixel_metrics(image,image,np.ones((20,20),bool));assert metric['non_target_psnr_infinite'] and metric['non_target_l1']==0
    receipt=dict(cpu_checks_passed=True,synthetic_projection_obb_fog_checks=True,scene_metrics_generated=False,cuda_available=torch.cuda.is_available(),scene_count=4,test_frames=48,operator_frame_attempts=288,source_checkpoints_verified=True,training_executed=False,decision_model_invoked=False)
    write(out/'CPU_CHECK.json',receipt);print(json.dumps(receipt,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','check','render','build','parameter-probe']);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--scene',type=int,choices=SCENES);p.add_argument('--limit',type=int,choices=range(1,13),default=12);p.add_argument('--frame',type=int,default=24)
    a=p.parse_args();out=a.output.resolve()
    if not (out==DEFAULT or DEFAULT in out.parents):raise ValueError('Outputs must remain inside section_4_3_editing; use a new child directory')
    out.mkdir(parents=True,exist_ok=True)
    try:
        if a.stage=='audit':audit(out);build(out)
        elif a.stage=='check':check(out)
        elif a.stage=='render':
            if a.scene is None:p.error('render requires --scene')
            render(out,a.scene,a.limit);build(out)
        elif a.stage=='parameter-probe':print(json.dumps(parameter_probe(out,a.scene or 621,a.frame),indent=2))
        else:build(out)
    except Exception:
        write(out/f'error_{a.stage}_{a.scene or "cpu"}.json',dict(stage=a.stage,scene=a.scene,error=traceback.format_exc(),training_executed=False));raise

if __name__=='__main__':main()
