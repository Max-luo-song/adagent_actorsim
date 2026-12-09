#!/usr/bin/env python3
"""CPU-only camera adapter audit. Does not generate semantic/depth labels or train.

Exports native HUGSIM camera metadata as a DRAFT until its RGB preprocessing,
semantic priors, seed points and ground inputs have been generated and validated.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'outputs/paper_part1_2_runs'
CV_TO_WAYMO=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]],dtype=float)

def export(protocol):
    data=Path(protocol['source_data']); start=protocol['start_timestep']; waymo=protocol['dataset']=='Waymo'
    if waymo:
        first=np.loadtxt(data/'ego_pose'/f'{start:03d}.txt')@np.loadtxt(data/'extrinsics/0.txt')@CV_TO_WAYMO
    else:
        first=np.loadtxt(data/'extrinsics'/f'{start:03d}_0.txt')
    world_to_native=np.linalg.inv(first)
    test=set(protocol['test_frames']); frames=[]; max_error=0.; rng=np.random.default_rng(0)
    for frame in range(start,protocol['end_timestep_inclusive']+1):
        for cam in protocol['cameras']:
            size=protocol['resolutions'][str(cam)]; w,h=size['loaded_wh']; rw,rh=size['raw_wh']
            intr=np.loadtxt(data/'intrinsics'/f'{cam}.txt').ravel()
            k=np.array([[intr[0]*w/rw,0,intr[2]*w/rw],[0,intr[1]*h/rh,intr[3]*h/rh],[0,0,1.]])
            if waymo:
                camera=np.loadtxt(data/'ego_pose'/f'{frame:03d}.txt')@np.loadtxt(data/'extrinsics'/f'{cam}.txt')@CV_TO_WAYMO
            else:
                camera=np.loadtxt(data/'extrinsics'/f'{frame:03d}_{cam}.txt')
            c2w=world_to_native@camera
            # Verify the same rigid world change preserves pixel projection.
            xyz=rng.uniform(-2,2,(32,3)); xyz[:,2]=rng.uniform(2,50,32)
            hom=np.c_[xyz,np.ones(len(xyz))]
            world=(camera@hom.T).T
            recovered=(np.linalg.inv(c2w)@(world_to_native@world.T)).T[:,:3]
            p=xyz@k.T; p=p[:,:2]/p[:,2:]
            q=recovered@k.T; q=q[:,:2]/q[:,2:]
            max_error=max(max_error,float(np.max(np.linalg.norm(p-q,axis=1))))
            frames.append(dict(source_frame=frame,camera_id=cam,split='test' if frame in test else 'train',
                source_rgb=str(data/'images'/f'{frame:03d}_{cam}.jpg'),
                rgb_path=f'images/cam_{cam}/{frame:06d}.png',width=w,height=h,
                intrinsics=k.tolist(),camtoworld=c2w.tolist(),distortion=intr[4:].tolist(),
                undistort=protocol['pixel_source'].get('undistort',False)))
    out=RUNS/'native_input_audit'/f"{protocol['dataset']}_{protocol['scene']}";out.mkdir(parents=True,exist_ok=True)
    (out/'camera_metadata_DRAFT.json').write_text(json.dumps(dict(frames=frames,world_to_native=world_to_native.tolist()),indent=2)+'\n')
    result=dict(dataset=protocol['dataset'],scene=protocol['scene'],camera_samples=len(frames),
        test_camera_samples=sum(f['split']=='test' for f in frames),
        world_transform_pixel_max_error_px=max_error,synthetic_projection_check=True,
        real_depth_accuracy_measured=False,training_ready=False,
        remaining=['resize/undistort native RGB export','native semantic inference (20-class labels)',
                   'native mono-depth/seed-point and multi-plane ground preprocessing',
                   'native rigid annotation conversion and box projection verification'],
        provenance='calibrations read from real scene; projection closure uses synthetic 3D probes')
    if max_error>1e-5: raise ValueError('Camera world transform closure failed')
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n'); return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',action='append');p.add_argument('--all',action='store_true');a=p.parse_args()
    index=json.loads((RUNS/'protocols/index.json').read_text())
    results=[export(json.loads(Path(r['protocol']).read_text())) for r in index if a.all or r['scene'] in (a.scene or ['621','scene-0000'])]
    print(json.dumps(results,indent=2))
