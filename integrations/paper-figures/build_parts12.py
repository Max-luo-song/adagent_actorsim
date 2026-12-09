#!/usr/bin/env python3
"""Audit and evaluate matched image / standalone LiDAR reconstruction evidence.

No training, camera-depth pseudo-LiDAR, policy, or closed-loop execution.
All discovered assets stay read-only; output is isolated to this paper export.
"""
import argparse
import csv
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'paper_assets_export/part1_2_reconstruction'
ROOTS=[ROOT,Path('/inspire/hdd/global_user/guoluosong-253108120129/adscenegraph'),Path('/inspire/hdd3/project/intelligent-driving-agent/guoluosong-253108120129/chery_workspace')]
SKIP={'.git','node_modules','__pycache__','.cache','conda_pkgs','pip_cache','hf_home','huggingface','.aws','.ssh','.codex','.agents','wandb','events'}
PROTECTED=('autonomous-patch-agent','autonomous_patch_agent','v9-cegar-e2e-v1','light-agent','campaigns','sealed','private_validation')

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def csvout(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def dataset(path):
    s=str(path).lower()
    return 'Waymo' if 'waymo' in s else 'nuScenes' if any(x in s for x in ['nuscene','nusc_','/nusc/','scene-0']) else 'other/unknown'
def scene_id(path):
    s=str(path);m=re.search(r'scene[-_](\d{3,6})',s,re.I)
    if m:return 'scene-'+m.group(1) if 'scene-' in m.group(0) else m.group(1)
    m=re.search(r'waymo[_/](\d+)',s,re.I)
    return m.group(1) if m else ''
def module_kind(path):
    s=str(path).lower();parts=set(Path(s).parts)
    if parts & {'lidargs','lidar_cpt','lidar_gs'}:return 'standalone_lidargs'
    if any(x in s for x in ['/code/hugsim/','/hugsim_release/','/hugsim/','hugsim_baseline']):return 'hugsim_image_candidate'
    return 'image_or_unknown'

def scan():
    OUT.mkdir(parents=True,exist_ok=True);files=[];groups=[];errors=[];totals=[];envs=set();links=[]
    for root in ROOTS:
        start=time.monotonic();count=0;dirs=0;selected=0
        if not root.exists():errors.append(dict(path=str(root),error='root missing'));totals.append(dict(root=str(root),exists=False));continue
        def onerror(e):errors.append(dict(path=e.filename,error=str(e)))
        for parent,children,names in os.walk(root,followlinks=False,onerror=onerror):
            p=Path(parent);dirs+=1
            if any(x in str(p) for x in PROTECTED):children[:]=[];continue
            if p==OUT or OUT in p.parents:children[:]=[];continue
            children[:]=[x for x in children if x not in SKIP and not any(z in x for z in PROTECTED)]
            # Find environment executables but avoid enumerating installed packages.
            if p.name=='bin':
                for name in ['python','python3','python3.10','python3.11','python3.9']:
                    if name in names and os.access(p/name,os.X_OK):envs.add(str(p/name))
            if p.name in ['site-packages','conda-meta','include','share']:
                children[:]=[];continue
            image_names=[];point_names=[]
            for name in names:
                count+=1;file=p/name;lower=name.lower();suffix=file.suffix.lower()
                if (suffix in ['.pth','.pt','.ckpt'] or 'checkpoint' in lower) and file.is_symlink():
                    links.append(dict(path=str(file),target=os.readlink(file),exists=file.exists()))
                if suffix in ['.png','.jpg','.jpeg']:image_names.append(name)
                if suffix in ['.npy','.npz','.ply','.pcd']:point_names.append(name)
                is_ckpt=suffix in ['.pth','.pt','.ckpt'] or bool(re.search(r'(?:lidar_cpt|chkpnt|checkpoint)[^/]*$',lower)) and suffix not in ['.py','.sh','.json','.yaml','.txt','.log']
                metric=suffix in ['.json','.csv','.txt','.log'] and any(x in lower for x in ['metric','eval','result','reconstruct','train.log'])
                config=lower in ['config.yaml','cfg_args','args.json','cfg_args.json','config.yml','config.json']
                entry=suffix in ['.py','.sh'] and ('lidargs' in str(p).lower()) and any(x in lower for x in ['render','eval','train','metric'])
                if is_ckpt or metric or config or entry:
                    try:stat=file.stat()
                    except OSError as e:errors.append(dict(path=str(file),error=str(e)));continue
                    kind='checkpoint' if is_ckpt else 'metric_candidate' if metric else 'config' if config else 'lidar_entry'
                    files.append(dict(path=str(file),kind=kind,bytes=stat.st_size,dataset=dataset(file),scene=scene_id(file),module_candidate=module_kind(file)));selected+=1
            if image_names or point_names:
                groups.append(dict(directory=str(p),dataset=dataset(p),scene=scene_id(p),module_candidate=module_kind(p),images=len(image_names),point_arrays=len(point_names),image_examples=sorted(image_names)[:6],array_examples=sorted(point_names)[:8]))
            # Raw frames remain counted by directory, without traversing known heavy trees.
            if p.name in ['images','sky_masks','dynamic_masks','road_masks','semantic_masks','instance_masks']:
                children[:]=[]
        totals.append(dict(root=str(root),exists=True,directories_visited=dirs,files_seen=count,selected_assets=selected,seconds=time.monotonic()-start))
        write(OUT/'scan_progress.json',dict(roots=totals,assets=files,render_and_array_directories=groups,errors=errors,symlink_checkpoints=links,environment_candidates=sorted(envs),complete=False))
        print(json.dumps(totals[-1]),flush=True)
    user=Path('/inspire/hdd/global_user/guoluosong-253108120129')
    env_roots=[Path('/opt/conda'),Path('/opt/pytorch'),Path('/root/.conda'),user/'env',user/'miniconda3',user/'anaconda3',user/'.conda']
    for p in [Path(sys.executable),ROOT/'code/HUGSIM/.pixi/envs/default/bin/python',Path('/usr/bin/python3')]:
        if p.exists():envs.add(str(p))
    for root in env_roots:
        if not root.is_dir():continue
        for parent,children,names in os.walk(root,followlinks=False):
            children[:]=[x for x in children if x not in ['site-packages','pkgs','include','share','lib','lib64','.cache']]
            p=Path(parent)
            if p.name=='bin' and 'python' in names:envs.add(str(p/'python'))
    efile=Path('/root/.conda/environments.txt')
    if efile.is_file():
        for line in efile.read_text().splitlines():
            p=Path(line.strip())/'bin/python'
            if p.is_file():envs.add(str(p))
    write(OUT/'scan_inventory.json',dict(roots=totals,assets=files,render_and_array_directories=groups,errors=errors,symlink_checkpoints=links,environment_candidates=sorted(envs),protected_subtrees_excluded=list(PROTECTED),scan_truncated=False))
    csvout(OUT/'asset_inventory.csv',files);csvout(OUT/'render_directory_inventory.csv',groups)
    return files

def environments():
    inventory=read(OUT/'scan_inventory.json');results=[];seen=set()
    probe='''import sys,json,importlib.util,os
r={'python':sys.executable,'prefix':sys.prefix,'version':sys.version.split()[0],'modules':{}}
for name in ['torch','gsplat','diff_lidargs_surfel_rasterization','diff_gaussian_rasterization','scipy','numpy','ninja']:
 try:
  spec=importlib.util.find_spec(name);r['modules'][name]={'discoverable':spec is not None,'origin':getattr(spec,'origin',None)}
  if name in ['torch','diff_lidargs_surfel_rasterization','gsplat'] and spec:
   mod=__import__(name);r['modules'][name]['imported']=True
   if name=='torch':r['torch']=mod.__version__;r['cuda_available']=mod.cuda.is_available();r['device_count']=mod.cuda.device_count()
 except Exception as e:r['modules'][name]={'imported':False,'error':repr(e)}
print('AUDIT_JSON='+json.dumps(r))
'''
    for value in inventory['environment_candidates']:
        p=Path(value)
        # Keep different conda prefixes, deduplicate aliases within one bin directory.
        key=str(p.parent.resolve())
        if key in seen:continue
        seen.add(key);env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/parts12_mpl',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        try:
            run=subprocess.run([str(p),'-B','-c',probe],capture_output=True,text=True,timeout=45,env=env)
            line=next((s[len('AUDIT_JSON='):] for s in run.stdout.splitlines() if s.startswith('AUDIT_JSON=')),None)
            result=json.loads(line) if line else {};result.update(requested_python=str(p),exit_code=run.returncode,stderr=run.stderr[-4000:],stdout_without_json='\n'.join(s for s in run.stdout.splitlines() if not s.startswith('AUDIT_JSON='))[-1000:])
        except Exception as e:result=dict(requested_python=str(p),error=repr(e))
        results.append(result);write(OUT/'environment_audit.json',results);print(json.dumps({k:result[k] for k in ['requested_python','torch','cuda_available','exit_code','error'] if k in result}),flush=True)
    return results

def checkpoint_metadata():
    import torch
    runs=read(OUT/'canonical_image_runs.json');records=[]
    for r in runs:
        try:
            value=torch.load(r['checkpoint'],map_location='cpu',mmap=True,weights_only=False);models=value.get('models',{})
            rec=dict(dataset=r['dataset'],scene=r['scene'],checkpoint=r['checkpoint'],load_succeeded=True,step=int(value.get('step',-1)),model_names=list(models),
                gaussian_counts={k:int(v['_means'].shape[0]) for k,v in models.items() if isinstance(v,dict) and '_means' in v},
                background_has_pbr_parameters=all(k in models.get('Background',{}) for k in ['_normals','_roughness','_asg_amplitude']))
            del value
        except Exception as e:rec=dict(dataset=r['dataset'],scene=r['scene'],checkpoint=r['checkpoint'],load_succeeded=False,error=repr(e))
        records.append(rec);write(OUT/'checkpoint_metadata.json',records)
    return records

AD=ROOTS[1]
OURS=AD/'Omniscenegraph/tmp/outputs'

def cfg_read(path):
    from omegaconf import OmegaConf
    return OmegaConf.to_container(OmegaConf.load(path),resolve=False)

def collect_image_runs():
    inventory=read(OUT/'scan_inventory.json');runs=[]
    for item in inventory['assets']:
        p=Path(item['path'])
        if p.name!='checkpoint_final.pth' or not p.is_relative_to(OURS):continue
        metrics=[]
        metric_paths=[*(p.parent/'metrics').glob('*test*.json'),*(p.parent/'metrics_eval').glob('*test*.json')]
        for f in sorted(metric_paths):
            try:
                r=read(f);keys=['image_metrics/test/'+x for x in ['psnr','ssim','lpips']]
                if all(k in r and isinstance(r[k],(int,float)) for k in keys):metrics.append((f,r))
            except (ValueError,OSError):continue
        config=p.parent/'config.yaml'
        if not config.is_file():continue
        cfg=cfg_read(config);d=cfg['data'];idx=d['scene_idx']
        ds=dataset(p);sid=str(idx) if ds=='Waymo' else (str(idx) if str(idx).startswith('scene-') else f'scene-{int(idx):04d}')
        images=p.parent/'videos_eval/test_set_40000_rgbs';gt=p.parent/'videos_eval/test_set_40000_gt_rgbs'
        entries=sorted(images.glob('*.png')) if images.is_dir() else []
        run=dict(dataset=ds,scene=sid,checkpoint=str(p),checkpoint_bytes=p.stat().st_size,run_directory=str(p.parent),config=str(config),
            cameras=d['pixel_source']['cameras'],test_image_stride=d['pixel_source']['test_image_stride'],start_timestep=d['start_timestep'],end_timestep=d['end_timestep'],
            render_directory=str(images),gt_render_directory=str(gt),test_render_count=len(entries),gt_export_count=len(list(gt.glob('*.png'))) if gt.is_dir() else 0,
            metrics_files=[str(f) for f,r in metrics],status='archived_original_test_metrics_available' if metrics else 'checkpoint_available_test_metrics_missing')
        if metrics:
            f,r=metrics[-1];run.update(metric_file=str(f),metric_sha256=sha(f),psnr_db=r['image_metrics/test/psnr'],ssim=r['image_metrics/test/ssim'],lpips=r['image_metrics/test/lpips'],
                metric_keys=['image_metrics/test/'+x for x in ['psnr','ssim','lpips']],numerical_source='archived_native_test_evaluator; not newly rendered in this session')
        runs.append(run)
    # A deterministic version choice, not best-score selection. Retain all runs.
    by={}
    for run in sorted(runs,key=lambda r:r['run_directory']):by[run['dataset'],run['scene']]=run
    write(OUT/'all_ours_image_runs.json',runs);write(OUT/'canonical_image_runs.json',list(by.values()))
    return list(by.values())

def inventories_and_tables():
    inv=read(OUT/'scan_inventory.json');runs=collect_image_runs()
    # Correct the broad discovery hints; a name containing "vs_lidargs" is not
    # a native LiDAR model, and camera-depth .pt is explicitly inadmissible.
    lidar_configs=[Path(a['path']) for a in inv['assets'] if Path(a['path']).name=='cfg_args' and 'lidar_cpt' in Path(a['path']).parts]
    lidar_audit=[]
    for f in lidar_configs:
        root=f.parent;weights=list(root.rglob('*.ply'))+list(root.rglob('*.pth'))+list(root.rglob('*.pt'))
        exports=list(root.rglob('render_test/*.pt'))
        lidar_audit.append(dict(directory=str(root),dataset=dataset(root),config=str(f),weight_files=[str(x) for x in weights],native_test_exports=[str(x) for x in exports],
            direct_children=sorted(x.name for x in root.iterdir()),status='model_candidate_requires_validation' if weights else 'configuration_only_no_saved_model',config_sha256=sha(f)))
    write(OUT/'lidar_directory_audit.json',lidar_audit)
    # Additional direct HUGSIM checkout is source-only on this mount; do not
    # mistake its data preparation scripts for released reconstruction weights.
    original=Path('/inspire/hdd/global_user/guoluosong-253108120129/HUGSIM')
    supplemental=[]
    if original.exists():
        for p,dirs,files in os.walk(original,followlinks=False):
            dirs[:]=[n for n in dirs if n not in SKIP and n not in ['images','samples','sweeps','site-packages']]
            for n in files:
                f=Path(p)/n
                if f.suffix in ['.pth','.pt'] or f.name=='point_cloud.ply':supplemental.append(str(f))
    write(OUT/'supplemental_hugsim_checkout.json',dict(root=str(original),exists=original.exists(),weight_candidates=supplemental,depth_replay_files_excluded=True))
    # No auto-admission from path names. A real same-frame triple must carry a
    # manifest identifying scene, camera, source frame, and all three images.
    manifest=OUT/'image_pairs.json'
    if not manifest.exists():write(manifest,dict(schema='matched_original_trajectory_rgb_v1',samples=[],admission='explicit same dataset/scene/frame/camera, native GT/HUGSIM/Ours RGB; no edited or pseudo-GT images'))
    image_rows=[];matrix=[]
    for r in runs:
        common=dict(dataset=r['dataset'],scene=r['scene'],trajectory='original',camera_ids=json.dumps(r['cameras']),test_render_count=r['test_render_count'],
            protocol='archived native test evaluator; original split; paired HUGSIM test-frame/calibration contract not available',comparison_admitted=False)
        image_rows.append(dict(**common,method='Ours (ActorSim scene backend)',psnr_db=r.get('psnr_db'),ssim=r.get('ssim'),lpips=r.get('lpips'),status=r['status'],
            checkpoint=r['checkpoint'],source_metrics=r.get('metric_file',''),source_metrics_sha256=r.get('metric_sha256',''),source_keys=json.dumps(r.get('metric_keys',[])),source_config=r['config'],
            command='Historical exact command not recovered; native tools/eval.py results reused; no new model forward'))
        image_rows.append(dict(**common,method='HUGSIM',psnr_db=None,ssim=None,lpips=None,status='matching_checkpoint_and_test_renders_not_found',checkpoint='',source_metrics='',
            required_action='Locate native HUGSIM scene checkpoint or reconstruct this scene with the same calibrated training/test split; not a measured baseline'))
        matrix.append(dict(dataset=r['dataset'],module='Ours original-trajectory image',scene=r['scene'],checkpoint=r['checkpoint'],metrics=r.get('metric_file',''),status=r['status'],missing='matched HUGSIM baseline; GT export' if r['gt_export_count']==0 else 'matched HUGSIM baseline'))
        matrix.append(dict(dataset=r['dataset'],module='HUGSIM image baseline',scene=r['scene'],checkpoint='',metrics='',status='not_found_in_scanned_roots',missing='native model and same-frame test renders; training needed only if no other archive can supply them'))
        matrix.append(dict(dataset=r['dataset'],module='Ours standalone LiDAR-GS',scene=r['scene'],checkpoint='',metrics='',status='no native model or paired test export found',missing='dataset-specific saved model, matching LiDAR calibration/GT and native test range/intensity/hit exports'))
    csvout(OUT/'inventory_matrix.csv',matrix);csvout(OUT/'table1_image_recon_vs_hugsim.csv',image_rows)
    md='# Inventory matrix\n\nComplete metadata scans; image files are counted per directory, not individually printed.\n\n'
    md+='| Root | Directories | Files examined | Selected assets | Errors |\n|---|---:|---:|---:|---:|\n'
    for r in inv['roots']:
        errors=sum(str(e.get('path','')).startswith(r['root']) for e in inv['errors'])
        md+=f'| `{r["root"]}` | {r.get("directories_visited",0):,} | {r.get("files_seen",0):,} | {r.get("selected_assets",0):,} | {errors} |\n'
    md+='\n| Dataset | Module | Scene | Status | Checkpoint / metric source |\n|---|---|---|---|---|\n'
    for r in matrix:md+=f'| {r["dataset"]} | {r["module"]} | {r["scene"]} | {r["status"]} | {r["checkpoint"] or r["missing"]}'+ ('<br>'+r['metrics'] if r['metrics'] else '')+' |\n'
    md+=f'\n{len(lidar_audit)} `lidar_cpt` configuration directories were checked recursively. Saved Gaussian/MLP weights and native test exports are listed explicitly in `lidar_directory_audit.json`; configuration files alone do not establish trained models. Camera-depth replays from older paper exports are excluded. An additional HUGSIM source checkout was checked separately; see `supplemental_hugsim_checkout.json`.\n'
    md+='\nAll alternate Ours runs and all raw discovered assets remain in all_ours_image_runs.json and asset_inventory.csv. Canonical selection uses lexicographically latest run directory per scene, never maximum PSNR. Missing exports are not automatically called missing training. Protected patch/private-validation subtrees were excluded.\n'
    envs=read(OUT/'environment_audit.json') if (OUT/'environment_audit.json').is_file() else []
    md+='\n## Visible Python environments\n\n| Python executable | Torch | CUDA | gsplat import | Native LiDARGS extension | Status |\n|---|---|---|---|---|---|\n'
    for e in envs:
        extension=e.get('modules',{}).get('diff_lidargs_surfel_rasterization',{})
        gsplat=e.get('modules',{}).get('gsplat',{})
        md+=f'| `{e["requested_python"]}` | {e.get("torch","not imported")} | {e.get("cuda_available","unknown")} | {gsplat.get("imported",gsplat.get("discoverable","unknown"))} | {extension.get("imported",extension.get("discoverable","unknown"))} | '+('timeout/error' if e.get('error') else 'probe completed')+' |\n'
    md+='\nNo Conda command or runnable `main` environment was found in the visible standard roots and scanned project trees. This describes the mounted environment, not all environments on disconnected GPU nodes. The NAVSIM probe timed out; static extension-path checks are retained separately. No package installation, CUDA-extension compilation, training or closed-loop job was started.\n'
    (OUT/'inventory_matrix.md').write_text(md)
    lines='| Dataset | Scene | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Evidence |\n|---|---|---|---:|---:|---:|---|\n'
    for r in image_rows:
        vals=[('—' if r.get(k) is None else f'{r[k]:.4f}') for k in ['psnr_db','ssim','lpips']]
        lines+=f'| {r["dataset"]} | {r["scene"]} | {r["method"]} | '+ ' | '.join(vals)+' | '+r['status']+' |\n'
    lines+='\nValues are real archived original-trajectory native-evaluator results, not a newly run matched HUGSIM comparison. Dashes are unmeasured. Exact source file, JSON keys, hash, camera IDs, checkpoint and configuration are in the CSV. Do not interpret these one-sided rows as an improvement over HUGSIM. Per-dataset macro means are reported separately, never pooled across datasets.\n'
    (OUT/'table1_image_recon_vs_hugsim.md').write_text(lines)
    aggregate=[]
    for ds in ['Waymo','nuScenes']:
        data=[r for r in runs if r['dataset']==ds and r.get('psnr_db') is not None]
        if data:
            import numpy as np
            aggregate.append(dict(dataset=ds,method='Ours archived scene backend',n_scenes=len(data),psnr_db=float(np.mean([r['psnr_db'] for r in data])),ssim=float(np.mean([r['ssim'] for r in data])),lpips=float(np.mean([r['lpips'] for r in data])),aggregation='unweighted macro mean of scene test means',matched_hugsim_comparison=False))
    csvout(OUT/'table1_dataset_macro_means.csv',aggregate)
    # Native-export re-evaluation is available without compiling a renderer.
    lp=OUT/'lidar_pairs.json'
    if not lp.exists():write(lp,dict(schema='standalone_lidargs_test_exports_v1',samples=[],
        required=['dataset','scene','frame','provider','gt_pt','render_pt','horizontal_fov_rad','native_renderer_source','checkpoint','provenance'],
        gt_schema='native train_composite_report gt_image=[hit,intensity,range], beam_inclinations, gt_objmask',
        render_schema='native render_test tensor=[predicted_hit_probability,intensity,range,optional_depth_distortion]',
        forbidden='camera-depth unprojection, model anchor centres, pseudo-GT, geometry audit replay'))
    write(OUT/'lidar_eval_protocol.json',dict(range='metres, no per-frame scale fit; GT-hit RMSE with predicted misses set to zero, plus joint-hit RMSE',
        raydrop='hit=1 in native export despite ray_drop variable name; probability >0.5; accuracy on gt_objmask sensor support, balanced accuracy additionally',
        chamfer_l1='0.5*(mean nearest Euclidean GT->pred + pred->GT), metres',chamfer_l2='sum of mean squared nearest distances, m^2',
        fscore='precision/recall at explicit Euclidean thresholds 0.1m and 0.2m',legacy_warning='Native legacy F-score threshold 0.05 may apply to squared CUDA distances; do not relabel as 5cm',
        coordinates='native LiDAR beam inclinations reversed by row; beta=-(column-W/2)/W*horizontal_fov_rad; explicit FOV required; no camera intrinsics',
        empty_pointsets='undefined metrics, never perfect zero error',native_depth_distortion_filter=False))
    write(OUT/'missing_reconstruction_jobs.json',[dict(dataset=r['dataset'],scene=r['scene'],ours_checkpoint=r['checkpoint'],ours_test_metrics=r.get('metric_file',''),
        hugsim='locate same-scene native reconstruction checkpoint and export matching original test views; train only if no archive can supply it',
        standalone_lidar='supply dataset-specific independent LiDARGS model bundle and native held-out ray-grid exports; current scan found neither',
        ours_image='ready archived metrics' if r.get('metric_file') else 'export/evaluate existing checkpoint; do not retrain merely for missing metrics') for r in runs])
    return runs,aggregate,lidar_audit

def fresh_image_pilots(runs,max_per_scene=2):
    import importlib.util
    import numpy as np
    from PIL import Image
    spec=importlib.util.spec_from_file_location('parts12_native_metrics',ROOT/'integrations/sensor-render-smoke/metrics.py');metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
    weights=ROOT/'outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4/lpips_metric_only.pth'
    lp=metrics.CheckpointLPIPS(weights);write(OUT/'lpips_provenance.json',dict(**lp.provenance,weights_sha256=sha(weights)))
    results=[];candidates=[]
    folder=OUT/'available_image_samples';folder.mkdir(exist_ok=True)
    for run in runs:
        pred_dir=Path(run['render_directory']);gt_dir=Path(run['gt_render_directory']);config=cfg_read(run['config']);data=config['data'];cams=run['cameras']
        paths=[p for p in sorted(pred_dir.glob('*.png')) if p.stem.endswith('_'+str(cams[0]))][:max_per_scene]
        for pred_path in paths:
            stem=pred_path.stem;ordinal=int(stem.split('_')[0]);camera=int(stem.split('_')[1]);frame=data['start_timestep']+(ordinal+1)*data['pixel_source']['test_image_stride']
            record=dict(dataset=run['dataset'],scene=run['scene'],source_frame=frame,camera_id=camera,eval_ordinal=ordinal,prediction=str(pred_path),source_config=run['config'],scope='fresh CPU single-frame original-trajectory check; NOT the full test-set table')
            try:
                pred=np.array(Image.open(pred_path).convert('RGB'));gt_path=gt_dir/pred_path.name
                if gt_path.is_file():gt=np.array(Image.open(gt_path).convert('RGB'));operations='existing native GT PNG, no resizing'
                else:
                    # Same resize-then-undistort preprocessing as CameraData.
                    native=Path(data['data_root'])/f'{int(data["scene_idx"]):03d}'
                    if not native.is_dir():native=AD/'data/waymo/processed/training'/f'{int(data["scene_idx"]):03d}'
                    raw=next((p for p in [native/'images'/f'{frame:03d}_{camera}.jpg',native/'images'/f'{frame:06d}_{camera}.jpg'] if p.is_file()),None)
                    if raw is None:raise FileNotFoundError('Native GT unavailable at '+str(native))
                    im=Image.open(raw).convert('RGB');nw,nh=im.size;h,w=pred.shape[:2];gt=np.array(im.resize((w,h),Image.Resampling.BILINEAR));operations='native JPG resized with PIL bilinear'
                    if data['pixel_source'].get('undistort'):
                        import cv2
                        intr=np.loadtxt(native/'intrinsics'/f'{camera}.txt');K=np.array([[intr[0]*w/nw,0,intr[2]*w/nw],[0,intr[1]*h/nh,intr[3]*h/nh],[0,0,1.]])
                        gt=cv2.undistort(gt,K,intr[4:]);operations+=' then cv2.undistort with native scaled calibration'
                    gt_path=folder/f'{run["dataset"]}_{run["scene"]}_{stem}_GT.png';Image.fromarray(gt).save(gt_path)
                    record['native_gt_source']=str(raw)
                if gt.shape!=pred.shape:raise ValueError('Unmatched GT/prediction dimensions')
                values=metrics.image_metrics(pred,gt,lp);record.update(status='measured',gt=str(gt_path),preprocessing=operations,**values,
                    prediction_sha256=sha(pred_path),gt_sha256=sha(gt_path),image_size=[pred.shape[1],pred.shape[0]])
                gray=gt.astype(float).mean(-1)/255;edge=np.abs(np.diff(gray[int(len(gray)*.4):],axis=1)).mean()
                candidates.append(dict(**record,content_edge_score=float(edge)))
            except Exception as e:record.update(status='not_measured',reason=repr(e))
            results.append(record);write(OUT/'fresh_image_pilot.json',results)
        print(f'CPU original-image checks: {run["dataset"]} {run["scene"]}',flush=True)
    csvout(OUT/'fresh_image_pilot.csv',results);write(OUT/'image_figure_candidates.json',candidates)
    return candidates

def image_figure():
    import numpy as np
    from PIL import Image
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    candidates=read(OUT/'image_figure_candidates.json') if (OUT/'image_figure_candidates.json').exists() else []
    chosen=[]
    for ds in ['Waymo','nuScenes']:
        options=[r for r in candidates if r['dataset']==ds]
        if options:chosen.append(max(options,key=lambda r:r['content_edge_score']))
    if not chosen:return dict(published=False,reason='No verified GT/Ours image pair')
    triples=read(OUT/'image_pairs.json')['samples'];verified=[]
    for r in triples:
        if r.get('trajectory')!='original':raise ValueError('Image comparison requires original trajectory')
        if not all(Path(r[k]).is_file() for k in ['gt','hugsim','ours']):raise FileNotFoundError('Missing matched image triple')
        if len({Image.open(r[k]).size for k in ['gt','hugsim','ours']})!=1:raise ValueError('Image triple dimensions differ')
        verified.append(r)
    fig,axes=plt.subplots(len(chosen),3,figsize=(15,4.5*len(chosen)),squeeze=False,gridspec_kw=dict(wspace=.025,hspace=.16))
    for row,r in enumerate(chosen):
        for key,path in [('gt_sha256',r['gt']),('prediction_sha256',r['prediction'])]:
            if sha(path)!=r[key]:raise ValueError('Figure source changed after CPU verification: '+path)
        gt=np.array(Image.open(r['gt']).convert('RGB'));pred=np.array(Image.open(r['prediction']).convert('RGB'));h,w=gt.shape[:2]
        # Fixed geometry-independent detail windows; never replace image content.
        boxes=[[int(.12*w),int(.64*h),int(.40*w),int(.91*h)],[int(.53*w),int(.38*h),int(.80*w),int(.65*h)]]
        match=next((v for v in verified if v['dataset']==r['dataset'] and str(v['scene'])==str(r['scene']) and v['source_frame']==r['source_frame'] and v['camera_id']==r['camera_id']),None)
        views=[gt,np.array(Image.open(match['hugsim']).convert('RGB')) if match else None,pred]
        for col,(array,title) in enumerate(zip(views,['Ground Truth','HUGSIM','Ours (ActorSim)'])):
            ax=axes[row,col];ax.axis('off');ax.set_box_aspect(h/w)
            if row==0:ax.set_title(title,fontsize=14,pad=9)
            if array is None:
                ax.set_facecolor('#f7f7f7');ax.text(.5,.5,'Matched baseline\nnot available',ha='center',va='center',fontsize=12,color='#555555');continue
            ax.imshow(array)
            for j,(x0,y0,x1,y1) in enumerate(boxes):
                ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#b93432',lw=.8,ls='--'))
                inset=ax.inset_axes([.01+j*.31,.76,.29,.23]);inset.imshow(array[y0:y1,x0:x1],interpolation='nearest');inset.set_xticks([]);inset.set_yticks([])
                for spine in inset.spines.values():spine.set_color('#b93432');spine.set_linewidth(.7)
        axes[row,0].text(-.015,.5,f'{r["dataset"]} {r["scene"]}\nframe {r["source_frame"]}, camera {r["camera_id"]}',rotation=90,ha='right',va='center',transform=axes[row,0].transAxes,fontsize=10)
    fig.subplots_adjust(left=.055,right=.995,top=.94,bottom=.035)
    for ext in ['png','pdf']:fig.savefig(OUT/f'fig2_image_recon_comparison.{ext}',dpi=300)
    plt.close(fig)
    status=dict(file_created=True,publication_ready=all(any(v['dataset']==r['dataset'] and str(v['scene'])==str(r['scene']) and v['source_frame']==r['source_frame'] and v['camera_id']==r['camera_id'] for v in verified) for r in chosen),
        selected=chosen,matching_baseline_triples=len(verified),no_fake_baseline=True,scope='Actual GT/Ours archived RGB and fresh CPU checks; missing HUGSIM panel explicitly blank; cannot establish superiority')
    write(OUT/'fig2_provenance.json',status);return status

def lidar_metrics():
    import numpy as np
    import torch
    from scipy.spatial import cKDTree
    manifest=read(OUT/'lidar_pairs.json');rows=[];figure_sample=None
    for sample in manifest['samples']:
        if sample.get('provider')!='independent_lidargs_native_rasterizer':raise ValueError('Independent native LiDAR renderer provenance required')
        for key in ['gt_pt','render_pt','checkpoint','native_renderer_source']:
            if not Path(sample[key]).is_file():raise FileNotFoundError(sample[key])
        gt=torch.load(sample['gt_pt'],map_location='cpu',weights_only=False);pr=torch.load(sample['render_pt'],map_location='cpu',weights_only=False)
        if not isinstance(gt,dict) or not {'gt_image','beam_inclinations','gt_objmask'}<=set(gt):raise ValueError('Native GT export schema mismatch')
        g=gt['gt_image'].numpy();p=pr.numpy();beam=np.asarray(gt['beam_inclinations']).reshape(-1);support=np.asarray(gt['gt_objmask']).squeeze()>.5
        if g.shape[1:]!=p.shape[1:] or g.ndim!=3 or p.shape[0]<3:raise ValueError('Native LiDAR ray grid mismatch')
        gh=(g[0]>.5)&support;ph=(p[0]>.5)&support;gr=g[2];rr=p[2]
        valid=gh&np.isfinite(gr)&(gr>0);joint=valid&ph&np.isfinite(rr)&(rr>0)
        if not support.any() or not valid.any():raise ValueError('Empty sensor support / GT-hit set')
        returned=np.where(ph&np.isfinite(rr)&(rr>0),rr,0);error=returned[valid]-gr[valid]
        hit_accuracy=float(np.mean(gh[support]==ph[support]));nmiss=int((valid&~ph).sum())
        H,W=gr.shape;fov=float(sample['horizontal_fov_rad'])
        if not 0<fov<=2*np.pi+1e-6 or len(beam)!=H:raise ValueError('Explicit FOV / beam calibration invalid')
        beta=-(np.arange(W)-W/2)/W*fov;alpha=beam[::-1]
        directions=np.stack([np.cos(alpha[:,None])*np.cos(beta)[None,:],np.cos(alpha[:,None])*np.sin(beta)[None,:],np.broadcast_to(np.sin(alpha[:,None]),(H,W))],-1)
        xyz0=(directions*gr[...,None])[valid];xyz1=(directions*returned[...,None])[ph&(returned>0)]
        rec=dict(dataset=sample['dataset'],scene=sample['scene'],frame=sample['frame'],range_rmse_gt_hit_m=float(np.sqrt(np.mean(error**2))),range_medae_gt_hit_m=float(np.median(np.abs(error))),
            range_rmse_joint_hit_m=float(np.sqrt(np.mean((rr[joint]-gr[joint])**2))) if joint.any() else None,ray_drop_accuracy=hit_accuracy,gt_hits=int(valid.sum()),pred_hits=len(xyz1),missed_gt_hits=nmiss,
            source_gt=sample['gt_pt'],source_render=sample['render_pt'],native_renderer=sample['native_renderer_source'],checkpoint=sample['checkpoint'],status='fresh_CPU_native_export_evaluation')
        if len(xyz1):
            d0=cKDTree(xyz1).query(xyz0,workers=2)[0];d1=cKDTree(xyz0).query(xyz1,workers=2)[0]
            rec.update(chamfer_l1_sym_m=float(.5*(d0.mean()+d1.mean())),chamfer_l2_sum_m2=float((d0*d0).mean()+(d1*d1).mean()))
            for tau in [.1,.2]:
                precision=float(np.mean(d1<tau));recall=float(np.mean(d0<tau));rec[f'fscore_{tau}m']=2*precision*recall/(precision+recall) if precision+recall>0 else 0.
        else:rec.update(chamfer_l1_sym_m=None,chamfer_l2_sum_m2=None,geometry_status='undefined: predicted point cloud empty')
        rows.append(rec)
        if figure_sample is None:figure_sample=(sample,g,p,valid,ph,xyz0,xyz1)
    if not rows:
            rows=[dict(dataset=ds,scene='none admitted',range_rmse_gt_hit_m=None,range_medae_gt_hit_m=None,ray_drop_accuracy=None,chamfer_l1_sym_m=None,chamfer_l2_sum_m2=None,**{'fscore_0.1m':None,'fscore_0.2m':None},
            status='not_measured',reason='No validated standalone LiDARGS weight/native test export in scanned roots; camera-depth pointcloud explicitly excluded') for ds in ['Waymo','nuScenes']]
    csvout(OUT/'table2_standalone_lidar_metrics.csv',rows)
    md='| Dataset | Scene | CD (m) ↓ | F@0.1m ↑ | Range RMSE (m) ↓ | MedAE (m) ↓ | Ray-hit/drop accuracy ↑ | Status |\n|---|---|---:|---:|---:|---:|---:|---|\n'
    for r in rows:
        values=[r.get(k) for k in ['chamfer_l1_sym_m','fscore_0.1m','range_rmse_gt_hit_m','range_medae_gt_hit_m','ray_drop_accuracy']]
        md+=f'| {r["dataset"]} | {r["scene"]} | '+' | '.join('—' if v is None else f'{v:.5f}' for v in values)+' | '+r['status']+' |\n'
    md+='\nDashes denote unmeasured quantities, not zero. Protocol is lidar_eval_protocol.json. Native standalone LiDAR range unprojection uses LiDAR beam calibration; camera depth, Gaussian anchors and geometric audit pointclouds are inadmissible.\n'
    (OUT/'table2_standalone_lidar_metrics.md').write_text(md)
    if figure_sample is not None:lidar_figure(*figure_sample)
    else:(OUT/'fig3_standalone_lidar_recon_STATUS.md').write_text('Fig. 3 is not generated: no validated GT/standalone-rendered LiDAR pair. No pointcloud or intensity image has been fabricated.\n')
    return rows

def lidar_figure(sample,g,p,valid,ph,xyz0,xyz1):
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for ax,xyz,title in zip(axes[0],[xyz0,xyz1],['GT LiDAR BEV','Rendered LiDAR BEV']):
        ax.scatter(xyz[:,0],xyz[:,1],c=xyz[:,2],s=.1,cmap='viridis',vmin=-3,vmax=3,rasterized=True);ax.set_aspect('equal');ax.set_xlim(0,80);ax.set_ylim(-40,40);ax.set_title(title);ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    vmax=float(np.percentile(g[2][valid],99));vmax=max(vmax,1)
    for j,(img,mask,title) in enumerate([(g,valid,'GT'),(p,ph,'Rendered')]):
        panel=axes[1,j];panel.axis('off');panel.set_title(title+' range / intensity')
        sub=panel.inset_axes([0,.52,1,.44]);sub.imshow(np.where(mask,img[2],np.nan),vmin=0,vmax=vmax,cmap='magma',aspect='auto');sub.axis('off')
        sub=panel.inset_axes([0,0,1,.44]);sub.imshow(np.where(mask,img[1],np.nan),vmin=0,vmax=1,cmap='gray',aspect='auto');sub.axis('off')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'fig3_standalone_lidar_recon.{ext}',dpi=300)
    plt.close(fig);write(OUT/'fig3_provenance.json',sample)

def skeleton(runs,aggregate,fig_status,lidar):
    lines=['# Section IV: Reconstruction Experiments','', '## A. Image Reconstruction','',
        '- Evaluate original-trajectory held-out views on Waymo and nuScenes; fix scene, camera, timestamp, calibration, resolution, split, and ego-mask convention across methods.',
        '- Report PSNR, SSIM, and LPIPS using the same valid pixels and LPIPS implementation. Keep scene means and dataset macro means distinct.',
        '- Current Table I contains archived native-evaluator results for the ActorSim scene backend only. No matched HUGSIM checkpoint/render pair was admitted; missing entries are not zero.',
        '- Additional CPU frame checks use actual exported RGB and GT with strict local LPIPS-Alex weights. They verify individual files and are not substituted for full-test means.', '',
        '**Table I. Original-trajectory image reconstruction.** PSNR (dB) ↑, SSIM ↑, LPIPS ↓. Report per-scene results and within-dataset macro means; include exact sample counts and mask conventions. Available values are historical evaluator measurements, not a new paired comparison.','',
        '| Dataset | Method | Scenes with archived metrics | PSNR ↑ | SSIM ↑ | LPIPS ↓ |','|---|---|---:|---:|---:|---:|']
    for r in aggregate:lines.append(f'| {r["dataset"]} | ActorSim scene backend (archived) | {r["n_scenes"]} | {r["psnr_db"]:.4f} | {r["ssim"]:.4f} | {r["lpips"]:.4f} |')
    for ds in ['Waymo','nuScenes']:lines.append(f'| {ds} | HUGSIM | 0 admitted | — | — | — |')
    lines+=['','**Fig. 2. Original-trajectory reconstruction examples.** Ground truth, HUGSIM, and ActorSim at identical scene/frame/camera coordinates; two fixed, identically positioned detail crops per view. The current export explicitly leaves unavailable HUGSIM panels blank and is a provisional layout, not evidence of an advantage over HUGSIM.','',
        '## B. Standalone LiDAR Reconstruction','',
        '- Use an independently trained LiDARGS scene model and its native range/intensity/ray-hit rasterizer, separate from image reconstruction and DepthLoss supervision.',
        '- Evaluate native held-out LiDAR ray grids with calibrated beam inclinations and explicit horizontal FOV. No camera-depth backprojection or Gaussian-anchor pointcloud is accepted.',
        '- Report symmetric nearest-neighbor Chamfer distance with units, F-score at explicit metric thresholds, GT-hit range RMSE/MedAE, joint-hit RMSE, and ray-hit/drop accuracy on sensor support.',
        '- Current audit found configuration-only LiDAR directories, not usable public-dataset weights or paired native test exports. All Table II entries remain unmeasured; Fig. 3 is deferred rather than synthesized.','',
        '**Table II. Standalone LiDAR reconstruction.** CD ↓, F@0.1m ↑, Range RMSE ↓, MedAE ↓, and ray-hit/drop accuracy ↑. Dashes indicate missing measurements; empty predicted clouds must not receive perfect zero geometric error.','',
        '| Dataset | CD (m) ↓ | F@0.1m ↑ | RMSE (m) ↓ | MedAE (m) ↓ | Ray accuracy ↑ |','|---|---:|---:|---:|---:|---:|','| Waymo | — | — | — | — | — |','| nuScenes | — | — | — | — | — |','',
        '**Fig. 3. Standalone LiDAR reconstruction.** GT and independently rendered LiDAR in a shared calibrated sensor frame: top, height-colored BEV with identical limits and matched detail windows; bottom, range and intensity projections on identical ray grids. This caption is reserved for validated native LiDAR outputs; no figure is currently generated.','']
    (OUT/'skeleton_part1_part2_en.md').write_text('\n'.join(lines))

def build_all(run_pilot=True):
    runs,aggregate,la=inventories_and_tables()
    if run_pilot:fresh_image_pilots(runs)
    image=image_figure();li=lidar_metrics();skeleton(runs,aggregate,image,li)
    write(OUT/'execution_summary.json',dict(scan_roots=read(OUT/'scan_inventory.json')['roots'],image_runs=len(runs),image_dataset_means=aggregate,
        fig2=image,fig3_generated=(OUT/'fig3_standalone_lidar_recon.png').exists(),lidar_measured_samples=sum(r['status']!='not_measured' for r in li),
        standalone_lidar_directories=len(la),standalone_lidar_weight_directories=sum(bool(r['weight_files']) for r in la),training_executed=False,closed_loop_executed=False,
        baseline_comparison_complete=False,source_experiments_modified=False))
    (OUT/'README.md').write_text('''# Sections IV-A / IV-B reconstruction evidence

Reproduce from the repository root with `bash integrations/paper-figures/run_parts12.sh`. The wrapper sources `integrations/_shared/env.sh` and uses its HUGSIM_PYTHON. Existing complete scans, environment probes and fresh-frame checks are reused. Run `build_parts12.py scan` explicitly to refresh discovery; it writes full machine-readable lists for all three roots, never a truncated console listing.

## Actual scope

- `inventory_matrix.md/.csv`: dataset x module x scene, exact checkpoints, metrics and missing items. `scan_inventory.json` / `asset_inventory.csv` / `render_directory_inventory.csv` preserve all discovery results. Protected patch/private-validation trees, package caches and raw-image subtrees are deliberately pruned as documented by the scanner; no such results enter these tables.
- `table1_image_recon_vs_hugsim.csv/.md`: actual archived native original-trajectory test metrics for 8 Waymo and 20 nuScenes scene backends, with missing matched HUGSIM rows. These are not newly rendered comparisons. Per-scene means use the source evaluator's protocol. The common benchmark release and complete cross-method mask/split/calibration parity have not been established. Do not use the macro means as an official benchmark or superiority claim.
- `test_render_count` is the number of available exported PNGs, not a recovered historical evaluator sample count. Five nuScenes scenes have archived test metrics but no exported test PNGs; their existing checkpoints need export, not automatic retraining.
- `fresh_image_pilot.csv/.json`: separate fresh CPU PSNR/SSIM/LPIPS-Alex checks, two camera-0 test views per scene where images exist. No resizing of predictions or downloaded/random LPIPS weights. If GT PNG is unavailable, native GT is resized then undistorted exactly as the native loader; operations and paths are recorded. Pilot numbers do NOT replace full-test means.
- `fig2_image_recon_comparison.png/.pdf`: 300 DPI provisional three-column layout, using real GT/Ours RGB. HUGSIM panels are explicitly blank because matching baseline images are absent. It is NOT publication-ready comparative evidence; no baseline pixels were invented. Insets are exact source crops.
- `table2_standalone_lidar_metrics.csv/.md`: unmeasured entries until validated native independent LiDARGS exports exist. `lidar_directory_audit.json` distinguishes configuration-only lidar_cpt directories from actual saved models. Image checkpoint names containing `lidar+cam` only indicate depth-supervised image reconstruction, not an independent LiDAR-GS model.
- `fig3_standalone_lidar_recon_STATUS.md`: no Fig. 3 is generated without real native GT/rendered LiDAR. No camera-depth, Gaussian-centre or prior geometric-audit cloud is substituted.
- `skeleton_part1_part2_en.md`: concise English structure, Table I/II, and Fig. 2/3 captions; no unmeasured advantage claims.

## Completing the missing experiments

`missing_reconstruction_jobs.json` lists every scene and missing branch. A missing render/metric is an export job when its checkpoint exists, not automatically a training job. HUGSIM requires its own prepared scene format and matched calibration/split; an unrelated KITTI or closed-loop score is inadmissible.

`image_pairs.json` accepts explicit original-trajectory same-scene/frame/camera triples. `lidar_pairs.json` describes native standalone held-out ray-drop exports from train_composite_report: GT dict gt_image/beam_inclinations/gt_objmask and render tensor hit-probability/intensity/range. Provide the native renderer source, saved model and explicit LiDAR FOV/provenance. Then `build_parts12.py lidar` evaluates with CPU KDTree, without compiling Chamfer CUDA. Distances and F-score thresholds are in lidar_eval_protocol.json. LiDAR beam-range reconstruction is allowed; camera-depth backprojection is forbidden. Never infer 360-degree FOV from panorama width or treat a squared-distance threshold as a metric distance.

Current execution did not train, render models on GPU, alter archived experiments, invoke a controller, or compile the missing LiDARGS extension. Environment availability is recorded per interpreter; disconnected remote GPU reports are not treated as current runtime access.
''')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['scan','environments','tables','checkpoints','pilot','figures','lidar','build']);a=p.parse_args()
    if a.stage=='scan':scan()
    elif a.stage=='environments':environments()
    elif a.stage=='tables':inventories_and_tables()
    elif a.stage=='checkpoints':checkpoint_metadata()
    elif a.stage=='pilot':fresh_image_pilots(read(OUT/'canonical_image_runs.json'))
    elif a.stage=='figures':image_figure()
    elif a.stage=='lidar':lidar_metrics()
    else:build_all(run_pilot=not (OUT/'fresh_image_pilot.json').exists())
