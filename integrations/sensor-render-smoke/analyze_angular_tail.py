#!/usr/bin/env python3
"""CPU attribution of the saved angular-match scan. No train/render invocation."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
from platform_io import read,write,asset,sha
from sensor_contracts import configuration
from optional_sensors import beams,FACE_DIRECTIONS
from recover_gpu_alignment import load_view
from decompose_alignment import pair,stats,native_mask,reference_points


def attribution(residual,mask):
    s=stats(residual[mask]);den=abs(residual).sum();sq=(residual**2).sum()
    s.update(abs_error_fraction=float(abs(residual[mask]).sum()/den) if den else 0.,
        squared_error_fraction=float((residual[mask]**2).sum()/sq) if sq else 0.)
    return s


def main(source,out):
    source=Path(source).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    frozen={str(p):sha(p) for p in source.rglob('*') if p.is_file()}
    report=read(source/'report.json');meta=read(source/'resolved_inputs/source_report.json');data=Path(meta['data_dir'])
    if report.get('native_reference_equal') is not True or report.get('native_camera_exactly_restored') is not True:raise ValueError('Native invariance evidence failed')
    cfg=configuration(dict(enabled=True,cube_resolution=512));allrays=beams(cfg)
    with np.load(source/'fresh/scan_512.npz',allow_pickle=False) as z:
        cloud=dict(xyz_sensor=z['xyz_sensor'].copy(),ray_index=z['ray_index'].copy(),range_m=z['range_m'][z['ray_index']])
        sensor_world=z['sensor_to_world'].copy();mount=z['sensor_to_ego'].copy()
    ego=sensor_world@np.linalg.inv(mount)
    rows=[];paired=[];point_rows=[];correlations={}
    for name,cid in [('CAM_FRONT',0),('CAM_FRONT_LEFT',1),('CAM_FRONT_RIGHT',2)]:
        v=load_view(source/'fresh/native_before'/name);p=pair(cloud,sensor_world,v);e=p['residual'];ab=abs(e);n=len(e)
        expected=next(x for x in report['rows'] if x['camera']==name)
        if n!=expected['projected_points'] or not np.isclose(ab.mean(),expected['camera_z_mae_m'],rtol=1e-10):raise ValueError('Cannot reproduce incoming report')
        ij=np.rint(p['uv']).astype(int)
        dist=np.loadtxt(data/f'intrinsics/{cid}.txt')[4:9]
        sky=native_mask(data/f'sky_masks/010_{cid}.png',v,dist)[ij[:,1],ij[:,0]]
        dyn=native_mask(data/f'dynamic_masks/all/010_{cid}.png',v,dist)[ij[:,1],ij[:,0]]
        pixels=np.c_[ij+.5,np.ones(n)]
        target_cam=pixels@np.linalg.inv(v['K']).T*p['camera_z'][:,None]
        transform=np.linalg.inv(sensor_world)@v['camera_to_world'];target_sensor=target_cam@transform[:3,:3].T+transform[:3,3]
        target_range=np.linalg.norm(target_sensor,axis=1)
        face=np.argmax(allrays[p['ray_index']]@FACE_DIRECTIONS.T,axis=1)
        axes=np.sort(abs(allrays[p['ray_index']]),axis=1)
        margin=45-np.rad2deg(np.arctan2(axes[:,1],axes[:,2]))
        valid=(v['depth_alpha']>=.9)&np.isfinite(v['depth'])&(v['depth']>0)
        local_max=maximum_filter(np.where(valid,v['depth'],0.),size=5,mode='nearest')
        local_min=minimum_filter(np.where(valid,v['depth'],np.inf),size=5,mode='nearest')
        jump=(local_max-local_min)[ij[:,1],ij[:,0]];edge=jump>2.
        lidar_uv,lidar_z=reference_points(data/'lidar/010.bin',v,ego)
        pixel_distance,nearest=cKDTree(lidar_uv).query(p['uv']-.5)
        support=pixel_distance<=2.;lz=lidar_z[nearest];delta=p['xyz_cam'][:,2]-lz
        masks=dict(all=np.ones(n,bool),sky=sky,dynamic=dyn,static_non_sky=~sky&~dyn,
            beyond_100m=target_range>100,within_100m=target_range<=100,
            depth_edge_5x5_gt2m=edge,not_depth_edge=~edge,
            seam_lt1deg=margin<1,seam_1_to3deg=(margin>=1)&(margin<3),seam_3_to10deg=(margin>=3)&(margin<10),seam_ge10deg=margin>=10,
            lidar_support_2px=support,no_lidar_support_2px=~support,
            scan_behind_lidar_gt1m=support&(delta>1),scan_ahead_lidar_gt1m=support&(delta< -1))
        for i in range(6):masks[f'cube_face_{i}']=face==i
        for lo,hi in [(0,20),(20,40),(40,80),(80,100),(100,float('inf'))]:masks[f'camera_z_{lo}_{hi}m']=(p['camera_z']>=lo)&(p['camera_z']<hi)
        order=np.argsort(ab)[::-1]
        for percentage in [1,5,10]:
            mask=np.zeros(n,bool);mask[order[:int(np.ceil(n*percentage/100))]]=True;masks[f'top_{percentage}pct_abs_residual']=mask
        for label,mask in masks.items():rows.append(dict(camera=name,stratum=label,**attribution(e,mask)))
        # Disjoint cross-table avoids adding overlapping range/edge/seam effects.
        for far in [False,True]:
            for ed in [False,True]:
                for se in [False,True]:
                    mask=((target_range>100)==far)&(edge==ed)&((margin<3)==se)
                    rows.append(dict(camera=name,stratum=f'cross_far{int(far)}_edge{int(ed)}_seam3deg{int(se)}',**attribution(e,mask)))
        for i in range(n):
            point_rows.append(dict(camera=name,ray_index=int(p['ray_index'][i]),u=float(p['uv'][i,0]),v=float(p['uv'][i,1]),
                scan_z_m=float(p['xyz_cam'][i,2]),camera_z_m=float(p['camera_z'][i]),scan_range_m=float(p['range_m'][i]),
                reference_range_m=float(target_range[i]),signed_error_m=float(e[i]),abs_error_m=float(ab[i]),
                cube_face=int(face[i]),seam_margin_deg=float(margin[i]),depth_patch_jump_m=float(jump[i]),
                sky=bool(sky[i]),dynamic=bool(dyn[i]),lidar_support_2px=bool(support[i]),lidar_z_m=float(lz[i]),
                lidar_pixel_distance=float(pixel_distance[i])))
        correlations[name]=dict(geometric_masks_are_proxies=True,ranked_top5_ids=[int(p['ray_index'][j]) for j in order[:int(np.ceil(n*.05))]],
            lidar_support_count=int(support.sum()),scan_minus_lidar=stats(delta[support]),camera_minus_lidar=stats((p['camera_z']-lz)[support]))
        im=Image.fromarray(v['rgb']);pen=ImageDraw.Draw(im)
        for j in order[:20]:
            x,y=ij[j];pen.ellipse((int(x)-3,int(y)-3,int(x)+3,int(y)+3),fill='red');pen.text((int(x)+4,int(y)),f'{ab[j]:.0f}m',fill='yellow')
        pen.rectangle((0,0,960,25),fill='black');pen.text((6,6),'Angular match: top20 Z residuals | red points; labels in metres',fill='white')
        im.save(out/(name+'_top20.png'))
        np.savez_compressed(out/(name+'_point_audit.npz'),**p,face=face,seam_margin_deg=margin,depth_jump_m=jump,
            sky=sky,dynamic=dyn,reference_range_m=target_range,lidar_supported=support,lidar_z=lz)
    keys=list(point_rows[0])
    with (out/'point_attribution.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(point_rows)
    with (out/'strata.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    # Exact zero-copy source RGB-D invariance and original runtime checks are
    # stronger evidence than comparing scalar summary scores.
    result=dict(status='offline_tail_analysis_completed',source=str(source),strata=rows,
        paired_scan_control=report['paired_scan_control'],lidar_diagnostics=correlations,
        ray_builder_max_matrix_error=max(x['matrix_max_error'] for x in report['ray_builder_audit']),
        native_reference_equal=report['native_reference_equal'],native_exactly_restored=report['native_camera_exactly_restored'],
        thresholds=dict(depth_edge='5x5 native expected-depth range >2m, valid alpha>=0.9',seam='angular distance to cube edge <1/3/10deg',
            lidar_support='nearest measured LiDAR pixel <=2px',max_range_m=100),
        masks_are_diagnostic_not_acceptance=True,new_GPU_render=False,training_executed=False,closed_loop_executed=False,
        input_report=asset(source/'report.json'),implementation=asset(__file__),wall_seconds=time.monotonic()-start)
    if any(sha(path)!=digest for path,digest in frozen.items()):raise ValueError('Historical GPU artifact changed')
    result['historical_files_verified_unchanged']=len(frozen)
    write(out/'summary.json',result)
    print(json.dumps(dict(summary=str(out/'summary.json'),historical_files_unchanged=len(frozen),wall_seconds=result['wall_seconds']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.source,a.output)
