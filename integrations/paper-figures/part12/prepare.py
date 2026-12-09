"""CPU preparation of isolated real-LiDAR packets and native HUGSIM cameras."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import numpy as np
from PIL import Image
from .raw_lidar import RUNS,ROOT,stream
from .geometry import directions,native_car_transform,native_car_vertices

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
def key(p):return f"{p['dataset']}_{p['scene']}"
def load_protocols(scenes):
    index=json.loads((RUNS/'protocols/index.json').read_text())
    return [(r,json.loads(Path(r['protocol']).read_text())) for r in index if not scenes or r['scene'] in scenes]

def lidar(protocol):
    out=RUNS/'lidar_data'/key(protocol);folder=out/'frames';folder.mkdir(parents=True,exist_ok=True)
    report=[]
    for frame,packet in stream(protocol):
        path=folder/f'{frame:06d}.npz'
        np.savez_compressed(path,**packet)
        pose=packet['lidar_to_world'];residual=np.max(abs(np.linalg.inv(pose)@pose-np.eye(4)))
        if residual>1e-8:raise ValueError('LiDAR pose closure failed')
        report.append(dict(frame=frame,file=str(path),hit_points=int(packet['hit'].sum()),shape=list(packet['range'].shape),
            timestamp_us=int(packet['timestamp_us']),ray_drop_ground_truth=bool(packet['ray_hit_observed']),
            source=str(packet['source']),pose_matrix_closure_max=float(residual)))
        if frame%25==0:print('Real LiDAR:',key(protocol),frame,flush=True)
    if len(report)!=protocol['end_timestep_inclusive']-protocol['start_timestep']+1:raise ValueError('Incomplete raw LiDAR sequence')
    write(out/'manifest.json',dict(schema='native_lidar_packets_v1',dataset=protocol['dataset'],scene=protocol['scene'],
          frames=report,training_frames=protocol['train_frames'],test_frames=protocol['test_frames'],
          camera_depth_used=False,decision_model_invoked=False,
          no_return_policy='Waymo: native observed zero returns; nuScenes: unobserved bins excluded from loss/accuracy'))
    return out

def resize_mask(path,wh,undistort,k,d):
    with Image.open(path) as image:a=np.array(image.resize(wh,Image.Resampling.NEAREST))
    if a.ndim==3:a=a[...,0]
    if undistort:
        import cv2
        a=cv2.undistort(a,k,d)
    return a>127

def hugsim(protocol):
    import cv2
    cv2.setNumThreads(2)
    audit=RUNS/'native_input_audit'/key(protocol)/'camera_metadata_DRAFT.json'
    if not audit.is_file():raise FileNotFoundError('Run export_part12_calibration.py first: '+str(audit))
    draft=json.loads(audit.read_text());out=RUNS/'hugsim_data'/key(protocol);out.mkdir(parents=True,exist_ok=True)
    source=Path(protocol['source_data']);annotations=json.loads((source/'instances/instances_info.json').read_text())
    world=np.asarray(draft['world_to_native']);track_poses={};verts={}
    # Native HUGSIM local car axes: length x, height y, width z. Dataset boxes:
    # length x, width y, height z. A proper rotation changes basis for both.
    local=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])
    for track,ann in annotations.items():
        if ann['class_name']!='Vehicle' and not ann['class_name'].startswith('vehicle.'):continue
        if ann['class_name'] in ('vehicle.bicycle','vehicle.motorcycle'):continue
        fields=ann['frame_annotations']
        train_sizes=[size for frame,size in zip(fields['frame_idx'],fields['box_size']) if frame in protocol['train_frames']]
        # A test-only actor still exists physically. Keep its known annotation
        # box/template, without using any test RGB or laser return for fitting.
        size=np.median(np.asarray(train_sizes),axis=0) if train_sizes else np.asarray(fields['box_size'][0])
        # Native axes x,y,z = dataset x,z,-y.
        verts[track]=native_car_vertices(size).tolist()
        for frame,pose in zip(fields['frame_idx'],fields['obj_to_world']):
            if protocol['start_timestep']<=frame<=protocol['end_timestep_inclusive']:
                track_poses.setdefault(frame,{})[track]=(world@native_car_transform(pose,size)).tolist()
    records=[]
    for f in draft['frames']:
        cam=f['camera_id'];frame=f['source_frame'];k=np.array(f['intrinsics']);d=np.array(f['distortion']);wh=(f['width'],f['height'])
        dest=out/f['rgb_path'];dest.parent.mkdir(parents=True,exist_ok=True)
        with Image.open(f['source_rgb']) as image:a=np.array(image.convert('RGB').resize(wh,Image.Resampling.BILINEAR))
        if f['undistort']:a=cv2.undistort(a,k,d)
        Image.fromarray(a).save(dest,compress_level=1)
        # These are coarse *known priors*, never fabricated 20-class predictions.
        road=resize_mask(source/'road_masks'/f'{frame:03d}_{cam}.png',wh,f['undistort'],k,d)
        sky=resize_mask(source/'sky_masks'/f'{frame:03d}_{cam}.png',wh,f['undistort'],k,d)
        sem=np.full(a.shape[:2],2,np.uint8);sem[sky]=10;sem[road]=0
        for name,value in [('semantics',sem),('masks',~resize_mask(source/'dynamic_masks/all'/f'{frame:03d}_{cam}.png',wh,f['undistort'],k,d))]:
            p=out/name/f'cam_{cam}'/f'{frame:06d}.npy';p.parent.mkdir(parents=True,exist_ok=True);np.save(p,value)
        ego_asset=next(x for x in protocol['ego_mask_assets'] if x['camera_id']==cam)
        if Path(ego_asset['path']).is_file():ego=resize_mask(ego_asset['path'],wh,f['undistort'],k,d)
        else:ego=np.zeros(a.shape[:2],bool)
        ep=out/'ego_masks'/f'cam_{cam}'/f'{frame:06d}.npy';ep.parent.mkdir(parents=True,exist_ok=True);np.save(ep,ego)
        records.append(dict(rgb_path=f['rgb_path'],camtoworld=f['camtoworld'],intrinsics=f['intrinsics'],
            width=f['width'],height=f['height'],timestamp=frame,source_frame=frame,camera_id=cam,
            split=f['split'],dynamics=track_poses.get(frame,{})))
    write(out/'meta_data.json',dict(frames=records,verts=verts))
    write(out/'bridge_contract.json',dict(dataset=protocol['dataset'],scene=protocol['scene'],
        frame_count=len(records),rigid_tracks=len(verts),semantic_prior='coarse road/sky masks only; no 20-class semantic prediction',
        semantic_training_enabled=False,initialization_status='native seed/ground preprocessing not yet generated',
        rigid_box_policy='fixed per-track median of TRAIN box sizes; source centers/rotations retained at all timestamps',
        rigid_origin_policy='native bottom-face origin, matching benz template; source centered boxes converted exactly',
        paper_baseline_label='HUGSIM native SH architecture, controlled data adapter; not an exact reproduction of original semantic preprocessing',
        archived_checkpoint_used=False,metadata_world_from_source=draft['world_to_native']))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['lidar','hugsim','seeds']);p.add_argument('--scene',action='append');p.add_argument('--all',action='store_true');a=p.parse_args()
    for r,protocol in load_protocols(None if a.all else a.scene or ['621','scene-0000']):
        if a.stage=='seeds':
            from .seeds import seed
            folder=seed(protocol)
        else:folder=(lidar if a.stage=='lidar' else hugsim)(protocol)
        print('Prepared',folder,flush=True)

if __name__=='__main__':main()
