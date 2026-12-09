#!/usr/bin/env python3
"""Fresh diagnostic render only. Never invokes a driving model or training."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
from platform_io import read,write,asset
P26=ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26'
JOB=P26/'scene_platform_v1/jobs/mock_197adce33a9987459f49d5ba'


def save_view(folder,view):
    from PIL import Image
    folder.mkdir(parents=True,exist_ok=False)
    Image.fromarray(view['rgb']).save(folder/'rgb.png')
    np.savez_compressed(folder/'raw.npz',**{k:np.asarray(view[k]) for k in ['depth','depth_alpha','K','camera_to_world']})
    write(folder/'receipt.json',dict(depth_encoding=view['depth_encoding'],rgb=asset(folder/'rgb.png'),raw=asset(folder/'raw.npz')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['check','run'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-id',default='0')
    p.add_argument('--assets-only',action='store_true',help='check only: validate SceneSpec and asset hashes without requiring CUDA')
    p.add_argument('--scan-angular-match',action='store_true',help='Diagnostic only: match scan eps2d/f^2 to the unchanged native front camera')
    p.add_argument('--compare-native-to',type=Path,help='Require native RGB-D/calibration equal to this previous GPU output before comparing scan metrics')
    p.add_argument('--resolutions',type=int,nargs='+',default=[128,512])
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(n<32 or n>512 for n in a.resolutions) or len(set(a.resolutions))!=len(a.resolutions):p.error('Unique cube resolutions 32..512 required')
    if a.assets_only and a.stage!='check':p.error('--assets-only is allowed only for check')
    start=time.monotonic();backend=None;lock=None;code=0;began=False
    try:
        manifest=read(JOB/'work/scene_manifest.json');context=read(JOB/'work/initial_context.json')
        source=read(manifest['source_report']);data=Path(source['data_dir'])
        neutral=P26/'bridge/smpl_tools/resources/smpl_neutral/SMPL_NEUTRAL.npz'
        required=[Path(source['checkpoint']),Path(source['source_config']),neutral,data/'lidar/010.bin']
        required += [data/d/f'{i}.txt' for d in ['intrinsics','extrinsics'] for i in [0,1,2]]
        required += [data/'images'/f'010_{i}.jpg' for i in [0,1,2]]
        missing=[str(f) for f in required if not f.is_file()]
        from probe_assets import prepare_scene_spec
        if missing:raise FileNotFoundError('Missing assets: '+json.dumps(missing))
        scene_spec,source_resolution=prepare_scene_spec(JOB/'work/scene_manifest.json',out)
        if a.compare_native_to is not None:
            reference_report=read(a.compare_native_to/'report.json')
            if reference_report['scene']!=source['scene'] or reference_report['source_frame']!=context['source_frame']:raise ValueError('Native reference scene/frame mismatch')
            from recover_gpu_alignment import load_view
            for name in ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']:load_view(a.compare_native_to/'fresh/native_before'/name)
        import torch
        check=dict(cuda_available=torch.cuda.is_available(),gpu_id=a.gpu_id,missing_paths=missing,scene=source['scene'],
            scene_preflight_passed=True,calibration_hashes_verified=len(source_resolution['calibration_files']),assets_only=a.assets_only,
            source_frame=context['source_frame'],source_timestamp_s=context['source_timestamp_s'],
            resolutions=a.resolutions,scan_angular_match=a.scan_angular_match,compare_native_to=str(a.compare_native_to) if a.compare_native_to else None,decision_model_invoked=False,training_executed=False,
            purpose='New standalone render diagnostic; not historical driving-release admission')
        write(out/'preflight.json',check)
        if missing:raise FileNotFoundError('Missing assets: '+json.dumps(missing))
        if a.stage=='check' and a.assets_only:print(json.dumps(check,indent=2));return
        if not check['cuda_available']:raise RuntimeError('CUDA unavailable; no new render or training executed')
        if a.stage=='check':print(json.dumps(check,indent=2));return
        folder=out/'fresh';folder.mkdir(exist_ok=False);began=True
        lock_path=ROOT/'outputs/gpu_test_service/worker.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
        lock=lock_path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        probe=subprocess.run(['nvidia-smi','-i',a.gpu_id,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        pids=[s.strip() for s in probe.stdout.splitlines() if s.strip() and s.strip()!=str(os.getpid())]
        if pids:raise RuntimeError('GPU is occupied by processes: '+','.join(pids))
        if (ROOT/'outputs/gpu_test_service/STOP').exists():raise RuntimeError('GPU service STOP present')
        # Reuse initialization support, not provider.check/run or frozen driving
        # admission. This new diagnostic records its own current-source inputs.
        sys.path.insert(0,str(ROOT/'integrations/light-cutin-diagnostic'))
        from common import configure
        configure()
        from scene_api import SceneSpec
        from sensor_backend import ClosedLoopFrameworkBackend
        print('Loading scene551 for a fresh render-only diagnostic',flush=True)
        backend=ClosedLoopFrameworkBackend(scene_spec)
        # Custom checkpoint loaders keep tensors outside registered modules.
        sys.path.insert(0,str(ROOT/'integrations/novel-view-distillation'))
        from framework import align_trainer_device
        align_trainer_device(backend.trainer,torch.device('cuda'))
        for name,state in backend.env.models.items():
            for field in state:state[field]=getattr(backend.trainer.models[name],field)
        sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
        from optional_sensors import render_cube,sample_cube
        from sensor_contracts import configuration
        sys.path.insert(0,str(Path(__file__).parent))
        from metrics import alignment
        pose=np.asarray(context['ego_to_world']);timestamp=context['source_timestamp_s']
        ray_audits=[];original=backend.dataset.prepare_online_render_data
        def prepare(*args,**kwargs):
            result=original(*args,**kwargs)
            cam=kwargs['target_cam_data']
            actual=result[0]['cam_infos']['camera_to_world'].detach().cpu().numpy()
            expected=pose@np.asarray(cam.cam_to_ego)
            error=float(np.abs(actual-expected).max())
            ray_audits.append(dict(width=int(cam.WIDTH),height=int(cam.HEIGHT),actual_camera_to_world=actual.tolist(),
                expected_camera_to_world=expected.tolist(),matrix_max_error=error))
            write(out/'ray_builder_audit.json',ray_audits)
            if error>1e-4:raise RuntimeError('Ray-builder pose differs from declared extrinsic: '+str(error))
            return result
        backend.dataset.prepare_online_render_data=prepare
        before=backend.render(pose,timestamp)
        native_reference_equal=None
        if a.compare_native_to is not None:
            from recover_gpu_alignment import load_view
            native_reference_equal=True
            for name,v in before['cameras'].items():
                reference=load_view(a.compare_native_to/'fresh/native_before'/name)
                native_reference_equal &= all(np.array_equal(v[k],reference[k]) for k in ['rgb','depth','depth_alpha','K','camera_to_world'])
            if not native_reference_equal:raise RuntimeError('Native reference differs; scan-only causal comparison is not admitted')
        for name,v in before['cameras'].items():save_view(folder/'native_before'/name,v)
        rows=[];paired_scan_control=[]
        for cube_resolution in a.resolutions:
            print('Rendering six cube faces at resolution',cube_resolution,flush=True)
            cfg=configuration(dict(enabled=True,cube_resolution=cube_resolution))
            from scan_options import matched_angular_eps,scan_eps_only
            scan_eps=matched_angular_eps(cube_resolution,float(before['cameras']['CAM_FRONT']['K'][0,0])) if a.scan_angular_match else None
            with scan_eps_only(backend.trainer,scan_eps):
                views=render_cube(backend,pose,timestamp,cfg)
            for i,v in enumerate(views):save_view(folder/f'cube_{cube_resolution}'/f'face_{i}',v)
            cloud=sample_cube(views,cfg)
            sensor_world=pose@np.asarray(cfg['sensor_to_ego'])
            np.savez_compressed(folder/f'scan_{cube_resolution}.npz',**cloud,sensor_to_world=sensor_world,sensor_to_ego=cfg['sensor_to_ego'])
            baseline_cloud=None
            if a.compare_native_to is not None:
                with np.load(a.compare_native_to/f'fresh/scan_{cube_resolution}.npz',allow_pickle=False) as z:
                    if not np.array_equal(z['sensor_to_world'],sensor_world):raise ValueError('Scan reference mounting/world pose differs')
                    baseline_cloud={k:z[k].copy() for k in ['xyz_sensor','ray_index','range_m']}
            from PIL import Image,ImageDraw
            canvas=Image.new('RGB',(1440,352),'#171717')
            for j,name in enumerate(['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']):
                v=before['cameras'][name]
                score,uv,residual=alignment(cloud['xyz_sensor'],sensor_world,v['camera_to_world'],v['K'],v['depth'],v['depth_alpha'])
                rows.append(dict(cube_resolution=cube_resolution,scan_eps2d=scan_eps if scan_eps is not None else .3,camera=name,**score))
                if baseline_cloud is not None:
                    from decompose_alignment import pair,stats
                    def compact(c):return dict(xyz_sensor=c['xyz_sensor'],ray_index=c['ray_index'],range_m=c['range_m'][c['ray_index']])
                    old=pair(compact(baseline_cloud),sensor_world,v);new=pair(compact(cloud),sensor_world,v)
                    common,oi,ni=np.intersect1d(old['ray_index'],new['ray_index'],return_indices=True)
                    paired_scan_control.append(dict(cube_resolution=cube_resolution,camera=name,common_count=len(common),
                        baseline_visible_count=len(old['residual']),candidate_visible_count=len(new['residual']),
                        baseline_on_common=stats(old['residual'][oi]),candidate_on_common=stats(new['residual'][ni])))
                im=Image.fromarray(v['rgb']);pen=ImageDraw.Draw(im)
                for (x,y),e in zip(uv,residual):
                    pen.point((int(x),int(y)),fill=(40,230,90) if e<=.25 else (255,180,40) if e<=1 else (255,40,40))
                canvas.paste(im.resize((480,320)),(j*480,32))
            ImageDraw.Draw(canvas).text((8,8),f'Fresh scene551 frame10 | cube={cube_resolution} | green <=.25m / yellow <=1m / red >1m',fill='white')
            canvas.save(folder/f'alignment_{cube_resolution}.png')
            write(out/'partial_metrics.json',rows)
        after=backend.render(pose,timestamp)
        restored=True
        for name,v in after['cameras'].items():
            save_view(folder/'native_after'/name,v)
            restored &= all(np.array_equal(v[k],before['cameras'][name][k]) for k in ['rgb','depth','depth_alpha','K','camera_to_world'])
        write(out/'native_restoration.json',dict(native_camera_exactly_restored=bool(restored)))
        if not restored:raise RuntimeError('Native camera output changed after diagnostic scans')
        modules=[]
        for name in ['backend','sensor_backend','models.trainers.base','models.trainers.scene_graph','datasets.base.pixel_source']:
            module=sys.modules.get(name)
            if module is not None and getattr(module,'__file__',None):modules.append(asset(module.__file__))
        write(out/'report.json',dict(status='diagnostic_completed_not_alignment_accepted',scene=551,source_frame=10,
            rows=rows,ray_builder_audit=ray_audits,native_camera_exactly_restored=restored,
            source_manifest=source_resolution['resolved_manifest'],source_resolution=asset(out/'resolved_inputs/resolution.json'),source_checkpoint=asset(source['checkpoint']),
            implementation=[asset(__file__),asset(Path(__file__).parent/'probe_assets.py'),asset(Path(__file__).parent/'scan_options.py'),asset(Path(__file__).parent/'decompose_alignment.py'),asset(Path(__file__).parent/'metrics.py'),asset(ROOT/'integrations/scene-platform/optional_sensors.py')]+modules,
            scan_angular_match=a.scan_angular_match,native_reference_equal=native_reference_equal,paired_scan_control=paired_scan_control,
            fresh_GPU_render=True,training_executed=False,decision_model_invoked=False,controller_invoked=False,
            alignment_accepted=False,wall_seconds=time.monotonic()-start,
            next='Inspect actual ray poses and raw cube depth at both resolutions before proposing a coordinate fix or starting model training'))
        print(json.dumps(dict(report=str(out/'report.json'),rows=rows),indent=2),flush=True)
    except Exception as exc:
        code=1;write(out/(a.stage+'_error.json'),dict(error=repr(exc),traceback=traceback.format_exc(),fresh_render_directory_created=began))
        traceback.print_exc()
    finally:
        if backend is not None:
            try:backend.close()
            except Exception as exc:write(out/'cleanup_error.json',dict(error=repr(exc)));code=1
        if lock is not None:lock.close()
        with (out/'commands.jsonl').open('a') as f:f.write(json.dumps(dict(argv=sys.argv,exit_code=code,wall_seconds=time.monotonic()-start))+'\n')
    if code:raise SystemExit(code)

if __name__=='__main__':main()
