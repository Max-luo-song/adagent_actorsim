#!/usr/bin/env python3
"""Scene551 archived-data smoke. Never renders, trains or calls a decision model."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
PLATFORM=ROOT/'integrations/scene-platform'
sys.path.insert(0,str(PLATFORM))
from platform_io import read,write,asset,verify
P26=ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26'
DEFAULT_JOB=P26/'scene_platform_v1/jobs/mock_197adce33a9987459f49d5ba'
DEFAULT_SCAN=P26/'scene_platform_v1/sensor_validation/jobs/sensor_scan_sync_v1'


def probe(command,out,name):
    import shlex
    try:
        r=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=90)
        code,stdout,stderr=r.returncode,r.stdout,r.stderr
    except FileNotFoundError as exc:
        code,stdout,stderr=127,'',repr(exc)
    except Exception as exc:
        code,stdout,stderr=1,'',repr(exc)
    folder=out/'logs';folder.mkdir(parents=True,exist_ok=True)
    (folder/(name+'.stdout.txt')).write_text(stdout)
    (folder/(name+'.stderr.txt')).write_text(stderr)
    return dict(command=shlex.join(command),exit_code=code,stdout=str(folder/(name+'.stdout.txt')),stderr=str(folder/(name+'.stderr.txt')))


def inventory(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    import numpy as np
    import torch
    probes=[probe(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],out,'gpu'),
        probe(['rg','-n','radar|雷达|side.channel|isolation|feeds_UniAD|feeds_controller','integrations/scene-platform','integrations/sr-hugsim/uniad_bridge.py','code/HUGSIM/gaussian_renderer/surface_sensor.py'],out,'sensor_search'),
        probe(['rg','-n','PSNR|SSIM|LPIPS|psnr|ssim|lpips','integrations/sr-origin-main/tools/eval_metrics_from_renders.py','integrations/sr-origin-main/utils/metrics_utils.py','integrations/novel-view-distillation/lighting_v4/evaluate.py'],out,'metric_search')]
    manifests=[args.source_job/'work/scene_manifest.json',args.scan_job/'work/scene_manifest.json']
    report=read(manifests[0])
    source=read(report['source_report'])
    assets=[Path(source[k]) for k in ('checkpoint','source_config','data_dir')]
    scan_report=args.scan_job/'work/sensor_validation/report.json'
    historical=read(scan_report) if scan_report.exists() else None
    history=P26/'novel_distillation_v4/lighting_ab/20261109T050625Z/report.json'
    result=dict(external_root=os.environ.get('HUGSIM_EXTERNAL_ROOT'),scene=source['scene'],cuda_available=torch.cuda.is_available(),numpy_version=np.__version__,
        probes=probes,source_manifests=[asset(p) for p in manifests],source_report=asset(report['source_report']),
        assets=[dict(path=str(p),exists=p.exists(),bytes=p.stat().st_size if p.is_file() else None) for p in assets],
        sensor_implementation=['integrations/scene-platform/sensor_contracts.py','integrations/scene-platform/optional_sensors.py','integrations/scene-platform/sensor_packets.py','integrations/scene-platform/sensor_validation.py'],
        invocation='driver_adapter.PlatformSession.render -> optional_sensors.Recorder -> PointCloudSource.capture',
        input='Current ego pose, source frame/time, native camera RGB/depth/opacity/K/poses; live Gaussian backend for independent scans',
        output='Simulated Gaussian expected-depth pointcloud; xyz_sensor, range/valid/ray/ring, mount, timestamps, NPZ/PLY/BEV/receipt',
        physical_radar=False,intensity_available=False,doppler_available=False,
        isolation='No model inference in this experiment; side-channel data stays in post-hoc diagnostic processing; frozen bridge ignores optional pointcloud metadata',
        existing_metric_scripts=['integrations/sr-origin-main/tools/eval_metrics_from_renders.py','integrations/sr-origin-main/tools/eval.py','integrations/novel-view-distillation/lighting_v4/evaluate.py'],
        historical_scan=dict(path=str(scan_report),status=historical.get('status'),checks=historical.get('checks')) if historical else None,
        historical_image_metrics=asset(history) if history.exists() else None,
        stale_status_file='integrations/scene-platform/validation_sensors_20261110.json predates completed GPU scan report; actual report takes precedence',
        known_missing_attempted_asset=str(P26/'scene_platform_v1/jobs/platform_cutin_verify_v3/work/B/run_report.json'),
        planned_mode='archived replay; no fresh GPU rendering, no weight update or closed-loop execution')
    write(out/'inventory.json',result)
    text=['# Inventory','',f"Scene: {source['scene']}; CUDA: {result['cuda_available']}",
        '', 'The sensor is simulated depth, not physical radar. It is diagnostic only.',
        '', 'Implementation: '+', '.join(result['sensor_implementation']),
        '', 'Historical independent Gaussian scan: '+str(scan_report),
        'Historical render metrics: '+str(history),
        '', 'The older validation_sensors_20261110.json is stale relative to the completed GPU scan artifacts.',
        '', 'Commands and exit codes:']
    text += [f"- `{r['command']}` -> {r['exit_code']}; logs: `{r['stdout']}`, `{r['stderr']}`" for r in probes]
    (out/'INVENTORY.md').write_text('\n'.join(text)+'\n')
    return dict(inventory=str(out/'inventory.json'),cuda_available=result['cuda_available'],probes=probes)


def digest(value):
    import numpy as np
    h=hashlib.sha256()
    def walk(x):
        if isinstance(x,np.ndarray):
            h.update(str((x.dtype.str,x.shape)).encode());h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x,dict):
            for k in sorted(x):h.update(str(k).encode());walk(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(type(x).__name__.encode())
            for y in x:walk(y)
        else:h.update(repr(x).encode())
    walk(value);return h.hexdigest()


def smoke(args):
    import numpy as np
    from PIL import Image,ImageDraw
    from metrics import image_metrics,alignment,sync_checks,CheckpointLPIPS
    from sensor_packets import PointCloudSource
    sys.path.insert(0,str(ROOT/'integrations/sr-hugsim'))
    from uniad_bridge import B,T,to_uniad
    out=args.output/'smoke'
    out.mkdir(parents=True,exist_ok=False)
    job,scan_job=args.source_job,args.scan_job
    work=job/'work';run=work/'B'
    task=read(job/'task.json');manifest=read(work/'scene_manifest.json');source=read(manifest['source_report'])
    scan_manifest=read(scan_job/'work/scene_manifest.json')
    initial=read(work/'initial_context.json');run_report=read(run/'run_report.json')
    # Only the common initial state is admitted; later archived driving ego poses
    # differ from the historical scan's stationary ego pose.
    frame=initial['source_frame'];index=0
    scenario=read(work/'scenario/scenario.json')
    if str(source['scene'])!='551' or task['scene_id']!='551':raise ValueError('Scene551 assets required')
    if manifest!=scan_manifest:raise ValueError('Camera/scan source manifests differ')
    if digest((work/'scenario/target_track.npz').read_bytes())!=digest((scan_job/'work/scenario/target_track.npz').read_bytes()):raise ValueError('Actor intervention scripts differ')
    pose=np.asarray(initial['ego_to_world'])
    origin=np.loadtxt(initial['source_origin']['path'])
    raw_pose=np.loadtxt(initial['initial_pose_source']['path'])
    native_pose=np.linalg.inv(origin)@raw_pose
    if not np.allclose(pose,native_pose,atol=1e-6,rtol=0):raise ValueError('Initial ego is not the native source pose; GT comparison invalid')
    path=run/'uniad_worker/step_000/observation.pkl'
    # Local trusted historical project artifact, not a user-supplied pickle.
    with path.open('rb') as f:obs,info=pickle.load(f)
    if info['source_frame']!=frame or info['depth_encoding']!='expected_camera_z_v1':raise ValueError('Archived observation source/depth semantics mismatch')
    if not np.isclose(info['timestamp'],run_report['observations'][0]['timestamp']):raise ValueError('Local simulation clock mismatch')
    if not np.allclose(run_report['observations'][0]['pose'],pose,atol=1e-8):raise ValueError('Archived camera ego pose mismatch')
    scan_report=read(scan_job/'work/sensor_validation/report.json')
    if scan_report['status']!='completed' or not all(scan_report['checks'].values()):raise ValueError('Historical scan differential failed')
    receipts=[(a,read(a['path'])) for a in scan_report['frame_receipts']['edited']]
    selected=[(a,r) for a,r in receipts if r['source_frame']==frame]
    if len(selected)!=1:raise ValueError('Missing unique same-source-frame independent scan')
    receipt_asset,receipt=selected[0];verify(receipt_asset)
    for member in ['points','ply','preview']:verify(receipt[member])
    with np.load(receipt['points']['path'],allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    # Cross-archive generation UUIDs differ. Equivalence is established from
    # manifest, script, pose, source clock and revision, not by UUID equality.
    context=dict(source_frame=frame,source_timestamp_s=frame/manifest['fps'],revision=1)
    sync=sync_checks(context,receipt,data,pose)
    if not sync['passed']:raise ValueError('Common-state synchronization gate failed: '+json.dumps(sync))
    from omegaconf import OmegaConf
    source_config=OmegaConf.load(source['source_config'])
    undistort=bool(source_config.data.pixel_source.undistort)
    cp=Path(source['checkpoint'])
    inputs=dict(camera_observation=asset(path),run_report=asset(run/'run_report.json'),camera_manifest=asset(work/'scene_manifest.json'),
        scan_manifest=asset(scan_job/'work/scene_manifest.json'),source_report=asset(manifest['source_report']),scan_receipt=receipt_asset,
        scan_points=receipt['points'],source_config=asset(source['source_config']),intervention_script=asset(work/'scenario/target_track.npz'),checkpoint=asset(cp),
        initial_pose=initial['initial_pose_source'],origin=initial['source_origin'],
        implementation=[asset(p) for p in sorted(Path(__file__).parent.glob('*.py'))])
    for key in ['initial_pose','origin']:verify(inputs[key])
    write(out/'inputs.json',inputs)
    lpips=None;lpips_error=None
    try:lpips=CheckpointLPIPS(cp)
    except Exception as exc:
        lpips_error=repr(exc);(out/'lpips_error.txt').write_text(traceback.format_exc())
    if lpips is not None:write(out/'lpips_provenance.json',lpips.provenance)
    camera_ids={'CAM_FRONT':0,'CAM_FRONT_LEFT':1,'CAM_FRONT_RIGHT':2}
    cameras={};calibration_checks={};gt={};image_rows=[]
    cv=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1.]])
    for name,cid in camera_ids.items():
        camera=info['cam_params'][name];intrinsic=camera['intrinsic'];w,h=intrinsic['W'],intrinsic['H']
        k=np.array([[w/(2*np.tan(intrinsic['fovx']/2)),0,intrinsic['cx']],[0,h/(2*np.tan(intrinsic['fovy']/2)),intrinsic['cy']],[0,0,1.]])
        mount=np.asarray(info['model_lidar_frame']['virtual_to_ego'])
        cam_ego=T.T@B.T@mount@np.linalg.inv(np.asarray(camera['l2c']))
        ext_path=Path(source['data_dir'])/'extrinsics'/f'{cid}.txt'
        native_camera=np.loadtxt(ext_path)@cv
        error=float(np.abs(cam_ego-native_camera).max())
        calibration_checks[name]=dict(source_extrinsic=asset(ext_path),matrix_max_error=error,passed=error<=1e-5)
        if not calibration_checks[name]['passed']:raise ValueError('Camera calibration mismatch: '+name)
        cameras[name]=dict(rgb=obs['rgb'][name],depth=obs['depth'][name],depth_alpha=obs['depth_alpha'][name],K=k,
            depth_encoding='expected_camera_z_v1',camera_to_ego=cam_ego,camera_to_world=pose@cam_ego)
        real=Path(source['data_dir'])/'images'/f'{source["start_timestep"]+frame:03d}_{cid}.jpg'
        with Image.open(real) as im:
            original_size=im.size
            if im.size!=(w*2,h*2):raise ValueError('Unexpected native/render scale: '+str(im.size))
            gt[name]=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BILINEAR))
        intrinsic_path=Path(source['data_dir'])/'intrinsics'/f'{cid}.txt'
        native_intrinsic=np.loadtxt(intrinsic_path)
        native_k=np.array([[native_intrinsic[0]/2,0,native_intrinsic[2]/2],[0,native_intrinsic[1]/2,native_intrinsic[3]/2],[0,0,1]],np.float32)
        intrinsic_error=float(np.abs(k-native_k).max())
        if intrinsic_error>1e-3:raise ValueError('Source intrinsic mismatch: '+name)
        calibration_checks[name].update(source_intrinsic=asset(intrinsic_path),intrinsic_max_error=intrinsic_error,reference_undistorted=undistort)
        if undistort:
            import cv2
            gt[name]=cv2.undistort(gt[name],native_k,native_intrinsic[4:9].astype(np.float32))
        gt_path=out/(name+'_reference.png');Image.fromarray(gt[name]).save(gt_path)
        score=image_metrics(obs['rgb'][name],gt[name],lpips)
        image_rows.append(dict(camera=name,source_frame=frame,reference=asset(real),original_size=original_size,
            render_size=[w,h],reference_resize='PIL bilinear exactly 0.5x, then cv2.undistort with source K/distortion when configured; full image, no mask',reference_undistorted=undistort,processed_reference=asset(gt_path),metrics=score))
    write(out/'calibration.json',calibration_checks)
    packet=dict(schema='unified_observation_v1',camera_order=list(('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT')),
        cameras=cameras,ego_to_world=pose,timestamp_s=context['source_timestamp_s'],source_frame=frame,
        training=False,formal_evaluation_admitted=False,edit_trust=info['edit_trust'],model_cache_token='archived-smoke')
    original_digest=digest(packet)
    disabled=PointCloudSource(dict(enabled=False)).capture(None,None)
    if disabled is not None:raise ValueError('Disabled sensor returned data')
    bridge_args=dict(speed_mps=info['ego_velo'],steering_rad=info['ego_steer'],command=info['command'],scene_token='smoke-isolation',dt=info['simulation_dt'])
    bridge_hashes={};rows=[];arms={}
    source_image_digest=digest(obs['rgb'])
    for arm,enabled,checked in [('A_image_only',False,False),('B_basic_radar',True,False),('C_radar_sync_checked',True,True)]:
        folder=out/arm;folder.mkdir()
        # Deliberately identical observations; sync checks gate admission but do
        # not alter renders, pointcloud, extrinsics or the reference image.
        model_packet=dict(packet)
        if enabled:model_packet['optional_pointcloud']=dict(xyz_sensor=data['xyz_sensor'],source_frame=frame,record_only=True)
        bridge_hashes[arm]=digest(to_uniad(model_packet,np.asarray(info['model_lidar_frame']['virtual_to_ego']),**bridge_args))
        artifacts=[]
        for r in image_rows:
            name=r['camera'];rgb=cameras[name]['rgb'];dest=folder/(name+'.png');Image.fromarray(rgb).save(dest)
            artifacts.append(asset(dest))
            geo=None
            if enabled:
                geo,uv,res=alignment(data['xyz_sensor'],data['sensor_to_world'],cameras[name]['camera_to_world'],cameras[name]['K'],cameras[name]['depth'],cameras[name]['depth_alpha'])
                overlay=Image.fromarray(rgb);pen=ImageDraw.Draw(overlay)
                for (x,y),error in zip(uv,res):
                    color=(40,230,90) if error<=.25 else (255,185,40) if error<=1 else (255,45,45)
                    pen.ellipse((int(x)-1,int(y)-1,int(x)+1,int(y)+1),fill=color)
                pen.rectangle((0,0,960,30),fill='black');pen.text((8,8),'Independent Gaussian scan | green <=.25m / yellow <=1m / red >1m | expected-depth residual',fill='white')
                overlay.save(folder/(name+'_scan_overlay.png'))
            rows.append(dict(arm=arm,camera=name,source_frame=frame,radar_enabled=enabled,sync_check_enabled=checked,
                psnr_db=r['metrics']['psnr_db'],ssim=r['metrics']['ssim'],lpips=r['metrics']['lpips'],
                geometry=geo,sync=sync if checked else None,rgb=asset(dest)))
        if enabled:
            np.savez_compressed(folder/'scan.npz',**data)
            artifacts.append(asset(folder/'scan.npz'))
        image_values=[r['metrics'] for r in image_rows]
        arms[arm]=dict(radar_enabled=enabled,sync_check_enabled=checked,radar_provider='gaussian_depth_scan_v1' if enabled else None,
            image_mean={k:float(np.mean([r[k] for r in image_values])) if all(r[k] is not None for r in image_values) else None for k in ('psnr_db','ssim','lpips')},
            images_identical_to_baseline=True,rgb_digest=source_image_digest,artifacts=artifacts)
        write(folder/'arm.json',arms[arm])
    isolation=dict(bridge_probe_hashes=bridge_hashes,identical_visual_bridge_input=len(set(bridge_hashes.values()))==1,
        source_packet_unchanged=digest(packet)==original_digest,decision_model_invoked=False,controller_invoked=False,
        current_test_scope='Actual to_uniad adapter probe only; not a full neural model isolation certification',
        pointcloud_use='post-hoc multimodal synchronization, geometry comparison and diagnostic exports only')
    if not isolation['identical_visual_bridge_input'] or not isolation['source_packet_unchanged']:raise ValueError('Side-channel isolation failed')
    # Fault injection is a separate checker sensitivity test, NEVER arm B.
    shifted=copy.deepcopy(receipt);shifted['sensor_to_world'][0][3]+=.5
    stale=copy.deepcopy(receipt);stale['source_timestamp_s']+=.1
    negative=dict(description='Artificial faults used only to test validation sensitivity; not experimental sensor observations',
        shifted_extrinsic_05m=sync_checks(context,shifted,data,pose),stale_timestamp_01s=sync_checks(context,stale,data,pose))
    if negative['shifted_extrinsic_05m']['passed'] or negative['stale_timestamp_01s']['passed']:raise ValueError('Sync checker failed fault injection')
    write(out/'isolation.json',isolation);write(out/'sync_checks.json',sync);write(out/'negative_controls.json',negative)
    # Compare full-resolution source/three arms; downscale only the presentation.
    names=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']
    canvas=Image.new('RGB',(1440,4*352),'#171717');pen=ImageDraw.Draw(canvas)
    for i,label in enumerate(['Real GT (source preprocessing)','A image only','B basic scan; unchecked','C same scan; metadata sync checked']):
        pen.text((8,i*352+5),label,fill='white')
        for j,name in enumerate(names):
            image=gt[name] if i==0 else cameras[name]['rgb']
            im=Image.fromarray(image).resize((480,320))
            canvas.paste(im,(j*480,i*352+28))
    canvas.save(out/'image_comparison.png')
    overlay=Image.new('RGB',(1440,352),'#171717')
    ImageDraw.Draw(overlay).text((8,7),'C: independent scan projected onto unchanged RGB; residual colours do not certify physical sensor accuracy',fill='white')
    for j,name in enumerate(names):
        im=Image.open(out/'C_radar_sync_checked'/(name+'_scan_overlay.png')).resize((480,320));overlay.paste(im,(j*480,32))
    overlay.save(out/'scan_projection_comparison.png')
    write(out/'image_reference_metrics.json',image_rows)
    columns=['arm','camera','source_frame','radar_enabled','sync_check_enabled','psnr_db','ssim','lpips','projected_points','camera_z_mae_m','camera_z_rmse_m','camera_z_median_abs_m','camera_z_p95_abs_m']
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for r in rows:
            flat={k:r.get(k) for k in columns};flat.update({k:v for k,v in (r['geometry'] or {}).items() if k in columns});writer.writerow(flat)
    result=dict(schema='radar_image_archived_smoke_v1',status='completed' if lpips else 'partial_missing_lpips',
        scene='551',source_frame=frame,samples=3,arms=arms,rows=rows,
        reused_archived_actual_gpu_outputs=True,fresh_gpu_render=False,fresh_scan=False,closed_loop_executed=False,
        historical_render_engine='project SR/PBR framework backend; A is an image-only configuration, not a re-run of stock HUGSIM',
        compared_radar_is_simulated_gaussian_depth=True,physical_radar_certified=False,
        scene_equivalence=dict(manifests_identical=True,intervention_scripts_identical=True,native_ego_pose_max_error=float(np.abs(pose-native_pose).max()),
            source_clock=context,calibration_checks=calibration_checks,cross_archive_generation_uuid_equality_required=False),
        sync_checks=sync,isolation=isolation,lpips_provenance=None if lpips is None else lpips.provenance,lpips_error=lpips_error,
        geometry_alignment_certified=False,metadata_sync_verified=sync['passed'],
        geometry_metric='Independent cubemap scan projected into native camera expected-depth; no occlusion/residual rejection. Not measured LiDAR GT.',
        image_metric_scope='Full source-native frame RGB versus real camera GT, bilinear 0.5x then source-configured cv2.undistort; no masks; training/holdout not certified',
        conclusion='B and C share identical sensor data and RGB; sync validation adds checks, not image quality improvement. No radar-assisted rendering or decision gain is established.',
        limitations=['Single source frame with three correlated camera views, not a generalization benchmark','No new GPU rendering; sensor-on/off render invariance has not been measured in a fresh paired renderer invocation','Existing multi-view reconstruction/exposure errors affect image metrics','Independent Gaussian expected-depth consistency is not physical radar/LiDAR accuracy','Checker negative controls are artificial and excluded from arm results'])
    write(out/'summary.json',result)
    (out/'RESULTS.md').write_text('# Scene551 archived smoke\n\n'+result['conclusion']+'\n\n'+
        'No inference, training, controller or fresh GPU rendering was executed.\n\n'+
        f"Image means (all three arms): {arms['A_image_only']['image_mean']}\n\n"+
        f"Sync checks: {sync}\n\n"+'Geometry rows and image scores: metrics.csv; exact provenance: inputs.json.\n')
    return dict(summary=str(out/'summary.json'),metrics=str(out/'metrics.csv'),image_comparison=str(out/'image_comparison.png'),
        projection_comparison=str(out/'scan_projection_comparison.png'),status=result['status'],image_mean=arms['A_image_only']['image_mean'],sync=sync)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['inventory','smoke'])
    p.add_argument('--output',type=Path,default=ROOT/'outputs/exp1_radar_vs_image/scene551_smoke_v1')
    p.add_argument('--source-job',type=Path,default=DEFAULT_JOB)
    p.add_argument('--scan-job',type=Path,default=DEFAULT_SCAN)
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    command_env={k:os.environ[k] for k in ['HUGSIM_EXTERNAL_ROOT','LD_LIBRARY_PATH','MPLCONFIGDIR','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'] if k in os.environ}
    began=time.monotonic();code=0
    try:
        result=(inventory if args.stage=='inventory' else smoke)(args)
        print(json.dumps(result,indent=2))
    except Exception as exc:
        code=1
        write(args.output/(args.stage+'_error.json'),dict(error=repr(exc),traceback=traceback.format_exc()))
        traceback.print_exc()
    finally:
        import shlex
        env=command_env
        record=dict(command=shlex.join([k+'='+v for k,v in env.items()])+' '+shlex.join([sys.executable,'-B',*sys.argv]),environment=env,cwd=str(ROOT),exit_code=code,wall_seconds=time.monotonic()-began)
        with (args.output/'commands.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    raise SystemExit(code)

if __name__=='__main__':main()
