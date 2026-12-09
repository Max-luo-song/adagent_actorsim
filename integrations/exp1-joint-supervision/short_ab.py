"""Fixed 6/60-step scene551 A/B fine-tuning and fresh held-out rendering.

Reuses the passed smoke implementation without changing its frozen sources.
"""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import csv
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import reuse_smoke as base
from ab_protocol import protocol, depth_statistics

np, torch = base.np, base.torch
ROOT = base.ROOT
DEFAULT_SMOKE = ROOT/'outputs/exp1_radar_vs_image/scene551_real_ablation/lidar_reuse_20261124T070656Z'


def verify_pins(pins):
    for p in pins:
        if base.sha(p['path']) != p['sha256']:
            raise ValueError('Frozen source/data changed: '+p['path'])


class SingleFrameSource(base.WaymoLiDARSource):
    """Only customize the single-frame timestamp singularity, not decoding."""
    def register_normalized_timestamps(self):
        self._normalized_time = torch.full_like(self._timesteps, self.start_timestep/198.)
        self._unique_normalized_timestamps = self._normalized_time.unique()


@lru_cache(maxsize=3)
def static_points(data_dir, config_path, frame):
    cfg = base.OmegaConf.load(config_path)
    loader = SingleFrameSource(cfg.data.lidar_source, data_dir, frame, frame+1, device=torch.device('cpu'))
    rays = loader.get_lidar_rays(0)
    xyz = rays['lidar_origins']+rays['lidar_viewdirs']*rays['lidar_ranges']
    mask = (loader.flow_classes[rays['lidar_mask']] == 0) & torch.isfinite(xyz).all(-1)
    xyz = xyz[mask]
    if not len(xyz):
        raise ValueError(f'No known-background LiDAR at frame {frame}')
    # Native loader already puts points in the requested start-ego frame.
    # Rebase that local world into the unchanged scene's first-ego world.
    world = ego_pose(data_dir, frame)
    transform = torch.as_tensor(world, dtype=xyz.dtype)
    return xyz @ transform[:3,:3].T + transform[:3,3]


def ego_pose(data_dir, frame):
    directory = Path(data_dir)/'ego_pose'
    # Keep float64 composition; Renderer.frame applies calibrated float32 once.
    return np.linalg.inv(np.loadtxt(directory/'000.txt')) @ np.loadtxt(directory/f'{frame:03d}.txt')


def depth_target(source, data, shape, frame):
    xyz = static_points(source['data_dir'], source['source_config'], frame).cuda()
    return base.sparse_z(xyz, data['cam_infos']['intrinsics'], data['cam_infos']['camera_to_world'], *shape)


def prepare(out, smoke):
    passed = base.read(smoke/'summary.json')
    if not passed['reload_passed'] or not passed['actual_parameter_difference']:
        raise ValueError('Requires passed independent-arm smoke')
    parent = base.validate(smoke)
    for arm in ['A','B']:
        if not base.read(smoke/arm/'reload.json')['passed']:
            raise ValueError('Missing smoke reload: '+arm)
    spec, resolved = base.prepare_scene_spec(base.JOB/'work/scene_manifest.json', out)
    source = spec.source
    if spec.frames != 199 or source['start_timestep'] != 0 or int(source['scene']) != 551:
        raise ValueError('Requires the original scene551 clock')
    if base.sha(source['checkpoint']) != next(p['sha256'] for p in parent['source_pins'] if p['path']==source['checkpoint']):
        raise ValueError('Parent differs from passed smoke')
    cfg = base.OmegaConf.load(source['source_config'])
    if cfg.data.pixel_source.test_image_stride != 10:
        raise ValueError('Parent split differs')
    if parent['depth']['w'] != .01:
        raise ValueError('Requires the frozen 0.01 depth weight')
    plan = dict(schema='scene551_short_ab_v1', **protocol(), scene=551, seed=0,
                manifest=resolved['resolved_manifest']['path'], parent_checkpoint=source['checkpoint'],
                source=source, trainable=parent['trainable'], learning_rates=parent['learning_rates'],
                rgb_weights=parent['rgb_weights'], depth=parent['depth'], smoke=str(smoke.resolve()),
                checkpoint_reuse='Always original parent; never pilot or smoke fine-tuned weights')
    files = [Path(__file__), Path(__file__).with_name('ab_protocol.py'), Path(__file__).with_name('run_ab.sh')]
    files += [Path(p['path']) for p in parent['source_pins']]
    files += [smoke/'summary.json', smoke/'A/reload.json', smoke/'B/reload.json']
    files += [ROOT/'integrations/sensor-render-smoke/metrics.py']
    # Freeze the runtime renderer tree too, not just this wrapper.
    runtime = Path(base.sys.modules[base.WaymoLiDARSource.__module__].__file__).resolve().parents[2]
    files += [p for group in ['datasets','models','utils'] for p in (runtime/group).rglob('*.py')]
    native = Path(source['data_dir'])
    frames = set(plan['test_frames'] + [f for f,c in plan['training_samples']] + [0])
    files += [native/'ego_pose'/f'{f:03d}.txt' for f in frames]
    files += [native/'lidar'/f'{f:03d}.bin' for f in frames if f != 0]
    files += [native/'images'/f'{f:03d}_{c}.jpg' for f in frames for c in [0,1,2]]
    files += [native/group/f'{c}.txt' for group in ['intrinsics','extrinsics'] for c in [0,1,2]]
    files += [ROOT/'integrations/chain-repair/phase46/cutin551_white_edge_v1/framework_snapshot/sensor_backend.py',
              ROOT/'integrations/chain-repair/phase46/cutin551_white_edge_v1/framework_snapshot/framework_backend/backend.py']
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(json.dumps(missing))
    plan['pins'] = [base.asset(p) for p in dict.fromkeys(files)]
    # Explicit CPU real-data equivalence check against the passed native loader:
    old = base.native_source(source)
    for frame in [1,2]:
        rays = old.get_lidar_rays(frame)
        xyz = rays['lidar_origins']+rays['lidar_viewdirs']*rays['lidar_ranges']
        mask = (old.flow_classes[rays['lidar_mask']] == 0) & torch.isfinite(xyz).all(-1)
        fresh = static_points(source['data_dir'],source['source_config'],frame)
        error = float((fresh-xyz[mask]).abs().max())
        if error > 1e-4:
            raise ValueError('Single-frame native loader world mismatch: '+str(error))
        plan.setdefault('loader_equivalence',[]).append(dict(frame=frame,max_xyz_error_m=error,points=len(fresh)))
    from metrics import CheckpointLPIPS
    metric = CheckpointLPIPS(source['checkpoint'])
    plan['lpips_provenance'] = metric.provenance
    if (out/'protocol.json').exists() and base.read(out/'protocol.json') != plan:
        raise ValueError('Existing protocol differs; use a new output directory')
    base.write(out/'protocol.json',plan)
    base.write(out/'preflight.json',dict(passed=True,cuda_available=torch.cuda.is_available(),
        train_eligible_frames=len(plan['train_frames']),actual_short_training_frames=len(set(f for f,c in plan['training_samples'])),
        native_test_views=len(plan['test_samples']),novel_visualization_views=len(plan['novel_samples']),
        gpu_training_executed=False,metrics_network_download=False))
    print(base.read(out/'preflight.json'),flush=True)


def load_plan(out):
    plan = base.read(out/'protocol.json')
    verify_pins(plan['pins'])
    return plan


@contextmanager
def gpu_guard(gpu_id):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no GPU training or evaluation executed')
    path = ROOT/'outputs/gpu_test_service/worker.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        base.fcntl.flock(lock,base.fcntl.LOCK_EX|base.fcntl.LOCK_NB)
        stop_check()
        probe = subprocess.run(['nvidia-smi','-i',gpu_id,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        if any(p.strip() and p.strip()!=str(os.getpid()) for p in probe.stdout.splitlines()):
            raise RuntimeError('GPU occupied: '+probe.stdout)
        yield


def stop_check():
    if (ROOT/'outputs/gpu_test_service/STOP').exists():
        raise RuntimeError('GPU service STOP present')


def train_arm(out,plan,phase,arm):
    count = plan['pilot_steps'] if phase=='pilot' else plan['short_steps']
    folder = out/phase/arm
    if (folder/'receipt.json').exists():
        done = base.read(folder/'receipt.json')
        if done['steps']!=count or done['protocol_sha256']!=base.sha(out/'protocol.json'):
            raise ValueError('Existing arm is incompatible')
        verify_pins([done['checkpoint']])
        print('Reuse completed '+str(folder),flush=True)
        return
    folder.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    backend,owner,renderer,_ = base.load_backend(plan)
    try:
        trainer = backend.trainer
        for model in [trainer,*trainer.models.values()]:
            for p in model.parameters():
                p.requires_grad_(False)
        selected = {}
        for key in plan['trainable']:
            model,field = key.split('.')
            selected[key] = getattr(trainer.models[model],field)
            selected[key].requires_grad_(True)
        before = {k:base.tensor_sha(v) for k,v in selected.items()}
        optimizer = torch.optim.Adam([dict(params=[v],lr=plan['learning_rates'][k.split('.')[1]]) for k,v in selected.items()])
        spec = importlib.util.spec_from_file_location('short_ab_rgb_losses',ROOT/'code/HUGSIM/utils/loss_utils.py')
        losses = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(losses)
        cfg = plan['depth']
        depth_fn = base.DepthLoss(loss_type=cfg['loss_type'],normalize=cfg['normalize'],use_inverse_depth=cfg['inverse_depth']) if arm=='B' else None
        history = []
        for index,(frame,camera) in enumerate(plan['training_samples'][:count]):
            stop_check()
            if time.monotonic()-start > plan['wall_seconds_per_arm']:
                raise TimeoutError('Wall resource limit reached; partial arm is not a completed comparison')
            if frame not in plan['train_frames']:
                raise ValueError('Test frame entered training')
            step_start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            data = renderer.frame(owner,ego_pose(plan['source']['data_dir'],frame),frame,camera)
            target,_,_ = renderer.original(owner,frame,camera)
            target = torch.as_tensor(target.copy(),device='cuda',dtype=torch.float32)/255.
            result = renderer.rgb(owner,data)
            rgb = plan['rgb_weights'][0]*losses.l1_loss(result['rgb'],target)
            rgb = rgb+plan['rgb_weights'][1]*(1-losses.ssim(result['rgb'].permute(2,0,1),target.permute(2,0,1)))
            total = rgb
            row = dict(step=index+1,frame=frame,camera=camera,rgb_loss=float(rgb.detach()),depth_loss=None)
            if depth_fn is not None:
                gt,projected = depth_target(plan['source'],data,result['rgb'].shape[:2],frame)
                depth = depth_fn(result['depth'],gt)
                total = total+cfg['w']*depth
                row.update(depth_loss=float(depth.detach()),projection=projected)
                if index==0:
                    grads = torch.autograd.grad(depth,[v for k,v in selected.items() if k.endswith('._means')],retain_graph=True,allow_unused=True)
                    magnitude = sum(float(g.detach().abs().sum()) for g in grads if g is not None)
                    if not np.isfinite(magnitude) or magnitude<=0:
                        raise ValueError('LiDAR static geometry gradient missing')
                    row['depth_geometry_grad_l1'] = magnitude
            if not torch.isfinite(total):
                raise ValueError('Nonfinite training loss')
            total.backward()
            grad_sum = 0.
            for key,value in selected.items():
                if value.grad is not None:
                    if not torch.isfinite(value.grad).all():
                        raise ValueError('Nonfinite gradient: '+key)
                    grad_sum += float(value.grad.abs().sum())
            if grad_sum<=0:
                raise ValueError('No trainable gradient')
            optimizer.step()
            torch.cuda.synchronize()
            row.update(total_loss=float(total.detach()),gradient_l1=grad_sum,seconds=time.monotonic()-step_start)
            history.append(row)
            base.write(folder/'progress.json',dict(completed_steps=index+1,required_steps=count,history=history))
            print(f'{phase}/{arm} {index+1}/{count}: RGB={row["rgb_loss"]:.6f}, depth={row["depth_loss"]}, {row["seconds"]:.2f}s',flush=True)
            del result,total,rgb,data,target
        changed = [k for k,v in selected.items() if base.tensor_sha(v)!=before[k]]
        if not changed:
            raise ValueError('No actual parameter change')
        checkpoint = torch.load(plan['parent_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
        for key,value in selected.items():
            name,field = key.split('.')
            checkpoint['models'][name][field] = value.detach().cpu().clone()
        destination = folder/'checkpoint_final.pth'
        torch.save(checkpoint,folder/'checkpoint_final.tmp')
        (folder/'checkpoint_final.tmp').replace(destination)
        del checkpoint
        cfg_copy = base.OmegaConf.load(plan['source']['source_config'])
        cfg_copy.data.lidar_source.load_lidar = arm=='B'
        if arm=='A':
            cfg_copy.trainer.losses.depth = None
        base.OmegaConf.save(cfg_copy,folder/'config.yaml')
        base.write(folder/'receipt.json',dict(arm=arm,phase=phase,steps=count,enable_lidar=arm=='B',
            initialized_from_parent=plan['parent_checkpoint'],protocol_sha256=base.sha(out/'protocol.json'),
            initial_tensor_sha256=before,selected_tensor_sha256={k:base.tensor_sha(v) for k,v in selected.items()},changed_parameters=changed,
            checkpoint=base.asset(destination),config=base.asset(folder/'config.yaml'),wall_seconds=time.monotonic()-start,
            observation_pointcloud_enabled=False,decision_model_invoked=False))
    finally:
        backend.close()


def evaluate_arm(out,plan,arm):
    folder = out/'evaluation'/arm
    if (folder/'receipt.json').exists():
        record = base.read(folder/'receipt.json')
        if record['protocol_sha256']!=base.sha(out/'protocol.json'):
            raise ValueError('Incompatible existing evaluation')
        verify_pins(record['files']+[record['checkpoint']])
        print('Reuse completed evaluation '+arm,flush=True)
        return
    folder.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    trained = base.read(out/'short'/arm/'receipt.json')
    if trained['steps']!=plan['short_steps'] or trained['protocol_sha256']!=base.sha(out/'protocol.json'):
        raise ValueError('Unmatched training budget/protocol')
    verify_pins([trained['checkpoint']])
    backend,owner,renderer,align = base.load_backend(plan)
    try:
        trainer = backend.trainer
        trainer.resume_from_checkpoint(trained['checkpoint']['path'],load_only_model=True)
        align(trainer,torch.device('cuda'))
        trainer.set_eval()
        for key,digest in trained['selected_tensor_sha256'].items():
            name,field = key.split('.')
            if base.tensor_sha(getattr(trainer.models[name],field))!=digest:
                raise ValueError('Reload tensor mismatch: '+key)
        from metrics import CheckpointLPIPS,image_metrics
        metric = CheckpointLPIPS(plan['parent_checkpoint'])
        from PIL import Image
        rows = []
        for frame,camera in plan['test_samples']:
            stop_check()
            data = renderer.frame(owner,ego_pose(plan['source']['data_dir'],frame),frame,camera)
            with torch.no_grad():
                rendered = renderer.rgb(owner,data)
            pred = (rendered['rgb'].clamp(0,1).cpu().numpy()*255).round().astype(np.uint8)
            gt,_,_ = renderer.original(owner,frame,camera)
            depth,projection = depth_target(plan['source'],data,pred.shape[:2],frame)
            reference = depth.cpu().numpy()
            estimate = rendered['depth'].squeeze(-1).cpu().numpy()
            if not np.isfinite(estimate).all():
                raise ValueError('Nonfinite rendered depth; cannot silently drop pixels')
            valid = (reference>.01)&(reference<80)
            error = estimate[valid]-reference[valid]
            sample = folder/f'{frame:03d}_{camera}'
            sample.mkdir()
            Image.fromarray(pred).save(sample/'rgb.png')
            Image.fromarray(gt).save(sample/'gt.png')
            np.savez_compressed(sample/'geometry.npz',error=error,reference_z=reference[valid],
                pixel_yx=np.stack(np.where(valid),axis=-1))
            stats = depth_statistics(error)
            bands = {}
            for low,high in plan['depth_bands_m']:
                mask = (reference[valid]>=low)&(reference[valid]<high)
                bands[f'{low:g}_{high:g}'] = depth_statistics(error[mask]) if mask.any() else None
            row = dict(frame=frame,camera=camera,**image_metrics(pred,gt,metric),geometry=stats,depth_bands=bands,
                       projection=projection,reference_sha256=base.tensor_sha(depth),fresh_gpu_render=True)
            base.write(sample/'metrics.json',row)
            rows.append(row)
            print(f'evaluate/{arm} {frame:03d}/{camera}: PSNR={row["psnr_db"]:.3f}, depthMAE={stats["mae_m"]:.3f}',flush=True)
            del rendered,data,depth
        for frame,camera,left in plan['novel_samples']:
            stop_check()
            shift = np.eye(4)
            shift[1,3] = left
            pose = ego_pose(plan['source']['data_dir'],frame) @ shift
            data = renderer.frame(owner,pose,frame,camera)
            with torch.no_grad():
                rendered = renderer.rgb(owner,data)['rgb'].clamp(0,1).cpu().numpy()
            path = folder/'novel'/f'{frame:03d}_{camera}_{left:+.1f}.png'
            path.parent.mkdir(exist_ok=True)
            Image.fromarray((rendered*255).round().astype(np.uint8)).save(path)
        base.write(folder/'metrics.json',rows)
        files = [base.asset(p) for p in folder.rglob('*') if p.is_file()]
        base.write(folder/'receipt.json',dict(checkpoint=trained['checkpoint'],protocol_sha256=base.sha(out/'protocol.json'),
            files=files,fresh_gpu_native_renders=len(rows),fresh_gpu_novel_renders=len(plan['novel_samples']),
            lpips=metric.provenance,selected_tensors_exact=True,wall_seconds=time.monotonic()-start,
            decision_model_invoked=False,novel_ground_truth_available=False))
    finally:
        backend.close()


def summarize(out,plan):
    from PIL import Image,ImageDraw
    summaries = {}
    rows_by_arm = {}
    flat = []
    for arm in ['A','B']:
        record = base.read(out/'evaluation'/arm/'receipt.json')
        verify_pins(record['files']+[record['checkpoint']])
        rows = base.read(out/'evaluation'/arm/'metrics.json')
        if [(r['frame'],r['camera']) for r in rows] != [tuple(x) for x in plan['test_samples']]:
            raise ValueError('Missing or extra evaluation samples')
        rows_by_arm[arm] = rows
        parts = [np.load(out/'evaluation'/arm/f'{f:03d}_{c}/geometry.npz') for f,c in plan['test_samples']]
        error = np.concatenate([x['error'] for x in parts])
        source_z = np.concatenate([x['reference_z'] for x in parts])
        summaries[arm] = dict(image_macro={k:float(np.mean([r[k] for r in rows])) for k in ['psnr_db','ssim','lpips']},
            image_macro_excluding_prior_diagnostic_frames={k:float(np.mean([r[k] for r in rows if r['frame'] not in plan['prior_diagnostic_test_frames']])) for k in ['psnr_db','ssim','lpips']},
            geometry_pooled=depth_statistics(error),
            geometry_bands={f'{lo:g}_{hi:g}':depth_statistics(error[(source_z>=lo)&(source_z<hi)]) if ((source_z>=lo)&(source_z<hi)).any() else None for lo,hi in plan['depth_bands_m']},
            training=base.read(out/'short'/arm/'receipt.json'),evaluation=record)
        for row in rows:
            flat.append(dict(arm=arm,frame=row['frame'],camera=row['camera'],psnr_db=row['psnr_db'],ssim=row['ssim'],lpips=row['lpips'],**row['geometry']))
    for a,b in zip(rows_by_arm['A'],rows_by_arm['B']):
        if a['reference_sha256']!=b['reference_sha256']:
            raise ValueError('A/B geometric reference differs')
        relative = f'{a["frame"]:03d}_{a["camera"]}/gt.png'
        if base.sha(out/'evaluation/A'/relative)!=base.sha(out/'evaluation/B'/relative):
            raise ValueError('A/B RGB reference differs')
    if summaries['A']['training']['selected_tensor_sha256']==summaries['B']['training']['selected_tensor_sha256']:
        raise ValueError('A/B actual parameters identical')
    with (out/'metrics.csv').open('w') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    # Fixed native GT/A/B and fixed ROI panels, never select by B's performance.
    visuals = out/'comparisons'
    visuals.mkdir(exist_ok=True)
    for frame in [10,90,170]:
        for camera in [0,1,2]:
            names = ['GT','A RGB-only','B RGB+LiDAR']
            paths = [out/'evaluation/A'/f'{frame:03d}_{camera}/gt.png',out/'evaluation/A'/f'{frame:03d}_{camera}/rgb.png',out/'evaluation/B'/f'{frame:03d}_{camera}/rgb.png']
            images = [Image.open(p).convert('RGB') for p in paths]
            for cropped in [False,True]:
                canvas = Image.new('RGB',(480*3,340),'white')
                draw = ImageDraw.Draw(canvas)
                for i,im in enumerate(images):
                    if cropped:
                        x0,y0,x1,y1 = plan['roi_xyxy_normalized']
                        im = im.crop((int(x0*im.width),int(y0*im.height),int(x1*im.width),int(y1*im.height)))
                    im.thumbnail((480,310))
                    canvas.paste(im,(i*480,30))
                    draw.text((i*480+8,8),names[i],fill='black')
                canvas.save(visuals/f'{frame:03d}_{camera}_{"roi" if cropped else "full"}.png')
    delta = {k:summaries['B']['image_macro'][k]-summaries['A']['image_macro'][k] for k in ['psnr_db','ssim','lpips']}
    delta['depth_mae_m'] = summaries['B']['geometry_pooled']['mae_m']-summaries['A']['geometry_pooled']['mae_m']
    base.write(out/'summary.json',dict(interpretation=plan['interpretation'],arms=summaries,delta_B_minus_A=delta,
        source_reference_equal=True,novel_has_no_gt=True,automatic_promotion=False,decision_model_invoked=False))
    text = '# Scene551 shared-parent supervision fine-tuning comparison\n\n'
    text += plan['interpretation']+'\n\n| Arm | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | pooled depth MAE m ↓ | RMSE m ↓ | p95 m ↓ |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for arm in ['A','B']:
        im = summaries[arm]['image_macro']; g = summaries[arm]['geometry_pooled']
        text += f'| {arm} | {im["psnr_db"]:.6f} | {im["ssim"]:.6f} | {im["lpips"]:.6f} | {g["mae_m"]:.6f} | {g["rmse_m"]:.6f} | {g["p95_abs_m"]:.6f} |\n'
    text += '\nEach arm: 60 identical scheduled updates, original common parent, then separately loaded and freshly rendered. RGB metrics are per-image macro means; geometry is pooled point residuals. All GT support is fixed independently of predictions.\n\n'
    text += 'Held-out source times are retrospective same-scene evaluation, not sealed generalization; 10/30/50 were used in prior diagnostics. Novel offsets have no real RGB/depth GT; only qualitative outputs are supplied. Improvement/decline is reported without automatic adoption. No driving policy was invoked.\n\n'
    text += 'B minus A: '+json.dumps(delta)+'\n'
    (out/'REPORT.md').write_text(text)
    print(json.dumps(delta,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','pilot','short','evaluate','report'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',type=Path,default=DEFAULT_SMOKE)
    parser.add_argument('--gpu-id',default='0')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=='prepare':
        prepare(out,args.smoke.resolve())
        return
    plan = load_plan(out)
    if args.stage=='report':
        summarize(out,plan)
        return
    if args.stage=='short':
        if not base.read(out/'pilot/pair.json')['passed']:
            raise ValueError('Matched pilot gate required')
        for arm in ['A','B']:
            pilot = base.read(out/'pilot'/arm/'receipt.json')
            if pilot['steps']!=plan['pilot_steps'] or pilot['protocol_sha256']!=base.sha(out/'protocol.json'):
                raise ValueError('Complete matched pilot required first')
    with gpu_guard(args.gpu_id):
        for arm in ['A','B']:
            torch.manual_seed(plan['seed'])
            np.random.seed(plan['seed'])
            if args.stage=='evaluate':
                evaluate_arm(out,plan,arm)
            else:
                train_arm(out,plan,args.stage,arm)
            gc.collect()
            torch.cuda.empty_cache()
        load_plan(out)
        if args.stage in ['pilot','short']:
            a,b = [base.read(out/args.stage/arm/'receipt.json') for arm in ['A','B']]
            ah,bh = [base.read(out/args.stage/arm/'progress.json')['history'] for arm in ['A','B']]
            if a['initial_tensor_sha256']!=b['initial_tensor_sha256']:
                raise ValueError('A/B initial parameters differ')
            if [(r['frame'],r['camera']) for r in ah]!=[(r['frame'],r['camera']) for r in bh]:
                raise ValueError('Training schedules differ')
            difference = abs(ah[0]['rgb_loss']-bh[0]['rgb_loss'])
            if difference>1e-6:
                raise ValueError('Initial identical-input RGB losses differ')
            base.write(out/args.stage/'pair.json',dict(passed=True,equal_steps=a['steps']==b['steps'],
                same_initial_selected_tensors=True,same_sample_order=True,initial_rgb_loss_difference=difference,
                wall_seconds_A=a['wall_seconds'],wall_seconds_B=b['wall_seconds'],
                seeded_but_cuda_atomic_bitwise_determinism_not_certified=True))
    if args.stage=='evaluate':
        summarize(out,plan)


if __name__=='__main__':
    main()
