"""Finalize generated metadata only; audit source kernels and coordinate contracts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from .raw_lidar import ROOT,RUNS
from .prepare import load_protocols,key,write
from .geometry import native_car_transform,native_car_vertices

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--finalize-native-metadata',action='store_true');a=parser.parse_args()
    roots=[ROOT/'code/scene_reconstruction/lidargs']
    chery=ROOT.parent/'chery_workspace'
    roots+=list(chery.glob('*/*/lidargs'))
    matches=[]
    for root in roots:
        if not root.is_dir():continue
        for path in root.rglob('*.cu'):
            if 'hfov' in path.read_text(errors='replace'):matches.append(str(path))
    kernel=RUNS/'sources/LiDAR-GS/submodules/diff_lidargs_surfel_rasterization/cuda_rasterizer/forward.cu'
    text=kernel.read_text()
    for needle in ('float beta = pi - atan2(point.y, point.x);','float p_c = beta / (2 * pi / float(W));',
                   'float2 pixf = { (float)pix.x, (float)pix.y};','float alpha_pix = beam_inclinations[H-1-pix.y];'):
        if needle not in text:raise ValueError('Upstream angular contract changed: '+needle)
    report=dict(kernel=str(kernel),kernel_sha256=sha(kernel),searched_lidar_source_roots=[str(p) for p in roots],
        local_hfov_cuda_source_matches=matches,horizontal_projection='u=(pi-atan2(y,x))*W/(2*pi)',
        inverse_ray='azimuth=pi-u*2*pi/W; elevation=beam[H-1-v]; integer pixel centers',
        accepted_hfov_radians=2*np.pi,other_hfov_rejected=True,waymo_half_pixel='yaw offset moved exactly into canonical-to-physical sensor extrinsic',
        nuScenes_grid='2048-column resampling; TRAIN ring medians; no fabricated fired no-return rays')
    write(RUNS/'bootstrap/hfov_source_audit.json',report)
    local=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])
    geometry=[]
    for item,protocol in load_protocols(['621','scene-0000']):
        folder=RUNS/'hugsim_data'/key(protocol);meta=json.loads((folder/'meta_data.json').read_text())
        contract=json.loads((folder/'bridge_contract.json').read_text());world=np.array(contract['metadata_world_from_source'])
        ann=json.loads((Path(protocol['source_data'])/'instances/instances_info.json').read_text());byframe={}
        for f in meta['frames']:byframe.setdefault(f['source_frame'],f['dynamics'])
        maximum=0.;size_error=0.;count=0;test_only=[];box_error=0.
        for track,vertices in meta['verts'].items():
            fields=ann[track]['frame_annotations']
            sizes=[s for frame,s in zip(fields['frame_idx'],fields['box_size']) if frame in protocol['train_frames']]
            if sizes:median=np.median(sizes,axis=0)
            else:median=np.asarray(fields['box_size'][0]);test_only.append(track)
            if a.finalize_native_metadata:
                meta['verts'][track]=native_car_vertices(median).tolist()
            for frame,pose,size in zip(fields['frame_idx'],fields['obj_to_world'],fields['box_size']):
                if frame not in byframe or track not in byframe[frame]:continue
                if a.finalize_native_metadata:
                    byframe[frame][track]=(world@native_car_transform(pose,median)).tolist()
                native_pose=np.array(byframe[frame][track])
                restored=np.linalg.inv(world)@native_pose@np.linalg.inv(native_car_transform(np.eye(4),median))
                maximum=max(maximum,float(np.max(abs(restored-np.array(pose)))))
                physical=np.linalg.inv(world)@native_pose
                corners=np.asarray(meta['verts'][track])@physical[:3,:3].T+physical[:3,3]
                src=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])*np.asarray(size)
                reference=src@np.array(pose)[:3,:3].T+np.array(pose)[:3,3]
                box_error=max(box_error,float(np.linalg.norm(corners[:,None,:]-reference[None,:,:],axis=-1).min(axis=1).max()))
                size_error=max(size_error,float(np.max(abs(median-np.asarray(size)))));count+=1
        if maximum>1e-7 or box_error>1e-7:raise ValueError('Native rigid pose/physical-box transform mismatch')
        if a.finalize_native_metadata:
            roles=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK_RIGHT','CAM_BACK']
            if protocol['dataset']=='nuScenes':
                for cid in protocol['cameras']:
                    for group in ('images','semantics','masks','ego_masks'):
                        alias=folder/group/roles[cid]
                        if not alias.exists():alias.symlink_to(f'cam_{cid}',target_is_directory=True)
            clock={}
            for source_frame in byframe:
                with np.load(RUNS/'lidar_data'/key(protocol)/'frames'/f'{source_frame:06d}.npz') as packet:
                    clock[source_frame]=int(packet['target_timestamp_us'] if 'target_timestamp_us' in packet else packet['timestamp_us'])
            first_clock=clock[protocol['start_timestep']]
            for frame in meta['frames']:
                frame['dynamics']=byframe[frame['source_frame']]
                frame['timestamp']=(clock[frame['source_frame']]-first_clock)/1e6
                if protocol['dataset']=='nuScenes':frame['rgb_path']=f"images/{roles[frame['camera_id']]}/{frame['source_frame']:06d}.png"
            write(folder/'meta_data.json',meta)
            contract['rigid_box_policy']='fixed per-track TRAIN median box dimensions; all source pose matrices retained'
            contract['test_only_rigid_tracks']=test_only
            contract['test_only_geometry_policy']='known source box dimension and native vehicle template; no test RGB or LiDAR seed'
            contract['rigid_origin_policy']='native bottom-face origin (negative local y), exactly matching benz template'
            contract['native_camera_names']='nuScenes CAM_FRONT/... aliases preserve native unicycle front-camera selection; Waymo original config unicycle=False'
            contract['native_clock']='seconds from first native timestamp; nuScenes interpolation target clock; raw LiDAR actual timestamp retained separately'
            write(folder/'bridge_contract.json',contract)
        geometry.append(dict(dataset=protocol['dataset'],scene=protocol['scene'],actor_pose_records=count,
            actor_pose_matrix_max_error=maximum,max_source_box_size_deviation_from_fixed_train_median_m=size_error,
            source_box_corner_max_discrepancy_m=box_error,
            native_box_scope='fixed rigid track dimensions; source frame-varying extents are not claimed identical',
            test_only_template_tracks=test_only,
            native_metadata_sha256=sha(folder/'meta_data.json'),protocol_sha256=item['sha256']))
    write(RUNS/'bootstrap/rigid_geometry_bridge_audit.json',geometry)
    receipt=RUNS/'bootstrap/extension_probe.json';preserved=RUNS/'bootstrap/user_4090_extension_smoke.json'
    if receipt.exists() and not preserved.exists():shutil.copy2(receipt,preserved)
    print(json.dumps(dict(kernel_audit=report,geometry=geometry),indent=2))

if __name__=='__main__':main()
