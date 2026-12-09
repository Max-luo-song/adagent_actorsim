#!/usr/bin/env python3
"""CPU decomposition of saved diagnostic renders; no historical file writes."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
from platform_io import read,write,asset,sha
from sensor_contracts import configuration
from optional_sensors import beams,FACE_DIRECTIONS,face_rotation,sample_cube
from recover_gpu_alignment import load_view


def sample_image(image,q,mode='nearest',offset=0.):
    """q is K-projected continuous image coordinates; raster centres are i+.5."""
    xy=q-offset;h,w=image.shape[:2]
    if mode=='nearest':
        ij=np.rint(xy).astype(int);inside=(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
        v=image[ij[:,1].clip(0,h-1),ij[:,0].clip(0,w-1)]
        return v,inside
    ij=np.floor(xy).astype(int);t=xy-ij
    inside=(ij[:,0]>=0)&(ij[:,0]+1<w)&(ij[:,1]>=0)&(ij[:,1]+1<h)
    x=ij[:,0].clip(0,w-2);y=ij[:,1].clip(0,h-2)
    value=(image[y,x]*(1-t[:,0])*(1-t[:,1])+image[y,x+1]*t[:,0]*(1-t[:,1])+
           image[y+1,x]*(1-t[:,0])*t[:,1]+image[y+1,x+1]*t[:,0]*t[:,1])
    return value,inside


def resample_cube(views,c,mode,offset):
    rays=beams(c);face=np.argmax(rays@FACE_DIRECTIONS.T,axis=1)
    ranges=np.zeros(len(rays),np.float32)
    for i,v in enumerate(views):
        ids=np.flatnonzero(face==i);local=rays[ids]@face_rotation(FACE_DIRECTIONS[i])
        uv=local@v['K'].T;q=uv[:,:2]/uv[:,2,None]
        z,good=sample_image(v['depth'],q,mode,offset)
        a,inside=sample_image(v['depth_alpha'],q,mode,offset)
        distance=z/local[:,2]
        okay=good&inside&np.isfinite(z)&np.isfinite(a)&(a>=c['minimum_opacity'])&(distance>=c['min_range_m'])&(distance<=c['max_range_m'])
        if mode=='bilinear':
            # Never blend a hit across an invalid/transparent corner.
            xy=q-offset;ij=np.floor(xy).astype(int);h,w=v['depth'].shape;x=ij[:,0].clip(0,w-2);y=ij[:,1].clip(0,h-2)
            for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
                okay &= (v['depth_alpha'][y+dy,x+dx]>=c['minimum_opacity'])&(v['depth'][y+dy,x+dx]>0)
        ranges[ids[okay]]=distance[okay]
    ids=np.flatnonzero(ranges>0)
    return dict(xyz_sensor=(rays[ids]*ranges[ids,None]).astype(np.float32),ray_index=ids,range_m=ranges[ids])


def pair(cloud,sensor_world,v,mode='nearest',offset=0.):
    world=cloud['xyz_sensor']@sensor_world[:3,:3].T+sensor_world[:3,3]
    inv=np.linalg.inv(v['camera_to_world']);local=world@inv[:3,:3].T+inv[:3,3]
    ids=np.flatnonzero(np.isfinite(local).all(1)&(local[:,2]>.01));local=local[ids]
    uv=local@v['K'].T;q=uv[:,:2]/uv[:,2,None]
    z,inside=sample_image(v['depth'],q,mode,offset);alpha,ok=sample_image(v['depth_alpha'],q,mode,offset)
    good=inside&ok&np.isfinite(z)&(z>0)&np.isfinite(alpha)&(alpha>=.9)
    return dict(ray_index=cloud['ray_index'][ids[good]],range_m=cloud['range_m'][ids[good]],xyz_cam=local[good],
                uv=q[good],camera_z=z[good],residual=local[good,2]-z[good])


def stats(values):
    x=np.asarray(values,float)
    if not len(x):return dict(count=0,mae_m=None,median_abs_m=None,sum_abs_m=0.)
    return dict(count=len(x),mae_m=float(abs(x).mean()),rmse_m=float(np.sqrt((x*x).mean())),
        median_abs_m=float(np.median(abs(x))),p95_abs_m=float(np.percentile(abs(x),95)),
        signed_median_m=float(np.median(x)),negative_fraction=float(np.mean(x<0)),sum_abs_m=float(abs(x).sum()))


def native_mask(path,v,distortion):
    import cv2
    with Image.open(path) as im:
        a=np.asarray(im.convert('L').resize((v['depth'].shape[1],v['depth'].shape[0]),Image.Resampling.BILINEAR))
    return cv2.undistort(a,v['K'].astype(np.float32),distortion.astype(np.float32))>0


def reference_points(binpath,v,ego):
    pc=np.memmap(binpath,dtype=np.float32,mode='r').reshape(-1,14)
    good=np.isfinite(pc[:,:6]).all(1);points=np.asarray(pc[good,3:6],float)
    transform=np.linalg.inv(v['camera_to_world'])@ego
    loc=points@transform[:3,:3].T+transform[:3,3]
    loc=loc[loc[:,2]>.01];uv=loc@v['K'].T;q=uv[:,:2]/uv[:,2,None]-.5
    ij=np.rint(q).astype(int);h,w=v['depth'].shape
    inside=(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
    loc,ij=loc[inside],ij[inside]
    flat=ij[:,1]*w+ij[:,0];order=np.argsort(loc[:,2],kind='stable');_,first=np.unique(flat[order],return_index=True)
    chosen=order[first]
    return ij[chosen].astype(float),loc[chosen,2]


def analyze(source,out):
    source=Path(source).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    originals=[p for p in source.rglob('*') if p.is_file()]
    frozen={str(p):sha(p) for p in originals}
    r=read(source/'report.json');resolution=read(source/'resolved_inputs/resolution.json')
    source_meta=read(source/'resolved_inputs/source_report.json');data_root=Path(source_meta['data_dir'])
    cameras={name:load_view(source/'fresh/native_before'/name) for name in ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']}
    checks={};rows=[];variants=[];raw_resolution=[];input_assets=[];saved_pairs={}
    old512=np.load(source/'fresh/scan_512.npz');sensor_world=old512['sensor_to_world'];mount=old512['sensor_to_ego'];ego=sensor_world@np.linalg.inv(mount)
    cv=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1.]])
    for name,cid in [('CAM_FRONT',0),('CAM_FRONT_LEFT',1),('CAM_FRONT_RIGHT',2)]:
        ext=data_root/f'extrinsics/{cid}.txt';intr=data_root/f'intrinsics/{cid}.txt';v=cameras[name]
        expected=ego@np.loadtxt(ext)@cv
        checks[name]=dict(camera_world_matrix_max_error=float(abs(v['camera_to_world']-expected).max()),
            camera_sensor_origin_separation_m=float(np.linalg.norm(v['camera_to_world'][:3,3]-sensor_world[:3,3])))
        input_assets += [asset(ext),asset(intr)]
    checks['mount']=dict(sensor_to_ego=mount.tolist(),declared_height_m=float(mount[2,3]),
        six_faces_matrix_max_error=max(float(abs(load_view(source/f'fresh/cube_512/face_{i}')['camera_to_world']-sensor_world@np.block([[face_rotation(FACE_DIRECTIONS[i]),np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]])).max()) for i in range(6)))
    for n in [128,512]:
        views=[load_view(source/f'fresh/cube_{n}/face_{i}') for i in range(6)]
        cfg=configuration(dict(enabled=True,cube_resolution=n))
        with np.load(source/f'fresh/scan_{n}.npz') as z:
            cloud=dict(xyz_sensor=z['xyz_sensor'].copy(),ray_index=z['ray_index'].copy(),range_m=z['range_m'][z['ray_index']])
        candidates=[('legacy',cloud,'nearest',0.),
            ('camera_half_pixel',cloud,'nearest',.5),
            ('cube_half_pixel',resample_cube(views,cfg,'nearest',.5),'nearest',0.),
            ('both_half_pixel',resample_cube(views,cfg,'nearest',.5),'nearest',.5),
            ('both_bilinear_half_pixel',resample_cube(views,cfg,'bilinear',.5),'bilinear',.5)]
        for name,cid in [('CAM_FRONT',0),('CAM_FRONT_LEFT',1),('CAM_FRONT_RIGHT',2)]:
            v=cameras[name];legacy=pair(cloud,sensor_world,v)
            historical=next(x for x in r['rows'] if x['cube_resolution']==n and x['camera']==name)
            if not np.isclose(stats(legacy['residual'])['mae_m'],historical['camera_z_mae_m'],rtol=1e-9):raise ValueError('Cannot reproduce historical residual')
            saved_pairs[n,name]=legacy
            for label,candidate,method,offset in candidates:
                result=pair(candidate,sensor_world,v,method,offset)
                common,li,ri=np.intersect1d(legacy['ray_index'],result['ray_index'],return_indices=True)
                variants.append(dict(resolution=n,camera=name,variant=label,all_stats=stats(result['residual']),
                    common_count=len(common),paired_legacy=stats(legacy['residual'][li]),paired_variant=stats(result['residual'][ri])))
            if n!=512:continue
            intr_path=data_root/f'intrinsics/{cid}.txt';dist=np.loadtxt(intr_path)[4:9]
            sky_path=data_root/f'sky_masks/010_{cid}.png';dyn_path=data_root/f'dynamic_masks/all/010_{cid}.png'
            sky=native_mask(sky_path,v,dist);dynamic=native_mask(dyn_path,v,dist)
            input_assets += [asset(sky_path),asset(dyn_path)]
            ij=np.rint(legacy['uv']).astype(int);sky_sample=sky[ij[:,1],ij[:,0]];dyn_sample=dynamic[ij[:,1],ij[:,0]]
            residual=legacy['residual'];total_abs=abs(residual).sum()
            # Coverage eligibility is independent of residual magnitude: use the
            # native camera-depth point's distance from the scan mounting point.
            pixel=np.c_[ij+.5,np.ones(len(ij))];p_cam=pixel@np.linalg.inv(v['K']).T*legacy['camera_z'][:,None]
            to_sensor=np.linalg.inv(sensor_world)@v['camera_to_world'];p_sensor=p_cam@to_sensor[:3,:3].T+to_sensor[:3,3]
            ref_range=np.linalg.norm(p_sensor,axis=1)
            eligible=(ref_range>=cfg['min_range_m'])&(ref_range<=cfg['max_range_m'])
            ref_elevation=np.rad2deg(np.arctan2(p_sensor[:,2],np.linalg.norm(p_sensor[:,:2],axis=1)))
            in_elevation=(ref_elevation>=cfg['elevation_min_deg'])&(ref_elevation<=cfg['elevation_max_deg'])
            groups={'all':np.ones(len(residual),bool),'sky':sky_sample,'non_sky':~sky_sample,'dynamic':dyn_sample,
                'static_non_sky':~sky_sample&~dyn_sample,'reference_outside_100m_sensor_range':ref_range>100,
                'reference_within_declared_range':eligible,'reference_outside_elevation':~in_elevation,'reference_within_range_and_elevation':eligible&in_elevation,'static_non_sky_in_range':~sky_sample&~dyn_sample&eligible}
            for lo,hi in [(0,20),(20,40),(40,80),(80,100),(100,float('inf'))]:
                groups[f'reference_camera_z_{lo}_{hi}m']=(legacy['camera_z']>=lo)&(legacy['camera_z']<hi)
            for region,mask in groups.items():
                s=stats(residual[mask]);rows.append(dict(camera=name,region=region,**s,abs_error_fraction=s['sum_abs_m']/total_abs if total_abs else 0.))
            # Nearest measured LiDAR projection within 2 pixels; diagnostic
            # support/occlusion proxy, not exact cross-sensor correspondence.
            lidar_uv,lidar_z=reference_points(data_root/'lidar/010.bin',v,ego)
            distance,nearest=cKDTree(lidar_uv).query(legacy['uv']-.5)
            support=distance<=2.;z=lidar_z[nearest];delta=legacy['xyz_cam'][:,2]-z
            li_groups={'lidar_support_within_2px':support,'scan_behind_lidar_gt_1m':support&(delta>1.),
                'scan_ahead_of_lidar_gt_1m':support&(delta< -1.),'scan_agrees_lidar_within_1m':support&(abs(delta)<=1.),'no_lidar_support_2px':~support}
            for region,mask in li_groups.items():
                s=stats(residual[mask]);rows.append(dict(camera=name,region=region,**s,abs_error_fraction=s['sum_abs_m']/total_abs if total_abs else 0.))
            write(out/(name+'_lidar_support.json'),dict(supported_count=int(support.sum()),scan_minus_lidar=stats(delta[support]),
                camera_depth_minus_lidar=stats((legacy['camera_z']-z)[support]),pixel_match_radius=2.,occlusion_proxy_only=True))
            np.savez_compressed(out/(name+'_decomposition.npz'),**legacy,sky=sky_sample,dynamic=dyn_sample,reference_range_m=ref_range,
                lidar_supported=support,lidar_z=z,lidar_pixel_distance=distance)
            im=Image.fromarray(v['rgb']);pen=ImageDraw.Draw(im)
            worst=np.argsort(abs(residual))[-20:]
            for index in worst:
                x,y=ij[index];e=abs(residual[index]);pen.ellipse((int(x)-3,int(y)-3,int(x)+3,int(y)+3),fill=(255,30,30))
                pen.text((int(x)+4,int(y)),f'{e:.0f}m',fill=(255,255,30))
            pen.rectangle((0,0,960,25),fill='black');pen.text((5,6),'Top-20 raw residuals; labels are absolute Z error, not object classes',fill='white')
            im.save(out/(name+'_worst_residuals.png'))
    # Same cubemap pose/FOV at two resolutions: compare the SAME raster-centre
    # rays. With K=(n/2,(n-1)/2) and centres i+.5, i_512=4*i_128+3.
    for i in range(6):
        low=load_view(source/f'fresh/cube_128/face_{i}');high=load_view(source/f'fresh/cube_512/face_{i}')
        idx=4*np.arange(128)+3;hd=high['depth'][np.ix_(idx,idx)];ha=high['depth_alpha'][np.ix_(idx,idx)]
        valid=(low['depth_alpha']>=.9)&(ha>=.9)&(low['depth']>0)&(hd>0)
        for distance_max in [100,float('inf')]:
            mask=valid&(hd<=distance_max)
            raw_resolution.append(dict(face=i,comparison='128 minus 512 at exact same camera-centre rays',max_high_depth_m=distance_max if np.isfinite(distance_max) else None,
                same_pose_matrix_max_error=float(abs(low['camera_to_world']-high['camera_to_world']).max()),**stats((low['depth']-hd)[mask])))
    input_assets.append(asset(data_root/'lidar/010.bin'))
    write(out/'variants.json',variants);write(out/'strata.json',rows);write(out/'same_ray_resolution.json',raw_resolution);write(out/'coordinate_checks.json',checks)
    columns=['camera','region','count','mae_m','median_abs_m','p95_abs_m','signed_median_m','negative_fraction','abs_error_fraction']
    with (out/'strata.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
    if any(sha(path)!=digest for path,digest in frozen.items()):raise ValueError('Historical artifact changed during analysis')
    result=dict(status='offline_decomposition_completed',source=str(source),output=str(out),rows=rows,variants=variants,
        same_ray_resolution=raw_resolution,coordinate_checks=checks,input_assets=input_assets,
        historical_artifacts_verified_unchanged=len(frozen),GPU_executed=False,training_executed=False,closed_loop_executed=False,
        interpretation='Strata are diagnostic only; raw MAE retained. Subset and interpolation metrics must not be passed off as historical raw metrics.',
        implementation=asset(__file__),wall_seconds=time.monotonic()-start)
    write(out/'summary.json',result)
    print(json.dumps(dict(summary=str(out/'summary.json'),historical_artifacts_unchanged=len(frozen),wall_seconds=result['wall_seconds']),indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();analyze(a.source,a.output)
