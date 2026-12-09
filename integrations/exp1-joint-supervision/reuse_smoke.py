"""Native LiDAR reuse smoke: check, one update per independent arm, reload.

No driving model, policy inputs, scene edits, or long-training entry point.
The saved models are smoke artifacts, not rendering-quality evidence.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'integrations/scene-platform'))
from platform_io import read, write, asset, sha
sys.path.insert(0, str(ROOT/'integrations/light-cutin-diagnostic'))
from common import configure
configure()
from backend import F
sys.path.insert(0, str(F))
from omegaconf import OmegaConf
from datasets.waymo.waymo_sourceloader import WaymoLiDARSource
from models.losses import DepthLoss
from datasets.utils.base_utils import project_points_to_image

sys.path.insert(0, str(ROOT/'integrations/sensor-render-smoke'))
from gpu_alignment_probe import JOB
from probe_assets import prepare_scene_spec


def sparse_z(xyz, K, c2w, height, width):
    """Reuse native projection; only add finite checks and nearest-Z reduction."""
    xyz = xyz[torch.isfinite(xyz).all(-1)]
    uv, z, valid = project_points_to_image(xyz, K, torch.linalg.inv(c2w), height, width)
    # gsplat uses pixel centres (i+.5, j+.5).
    xy = torch.floor(uv).long()
    valid &= torch.isfinite(z) & torch.isfinite(uv).all(-1)
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    idx = xy[valid, 1]*width + xy[valid, 0]
    depth = torch.full((height*width,), float('inf'), device=xyz.device)
    depth.scatter_reduce_(0, idx, z[valid], reduce='amin', include_self=True)
    depth[~torch.isfinite(depth)] = 0
    return depth.reshape(height, width), dict(projected_points=int(valid.sum()), occupied_pixels=int((depth > 0).sum()))


def native_source(source):
    cfg = OmegaConf.load(source['source_config'])
    # Start at the parent's origin, not frame 10: otherwise world origins differ.
    return WaymoLiDARSource(cfg.data.lidar_source, source['data_dir'], 0, 3, device=torch.device('cpu'))


def prepare(out):
    spec, resolution = prepare_scene_spec(JOB/'work/scene_manifest.json', out)
    if spec.source['start_timestep'] != 0 or spec.frames != 199:
        raise ValueError('This smoke requires the checked scene551 full source clock')
    cfg = OmegaConf.load(spec.source['source_config'])
    lidar = native_source(spec.source)
    frames = []
    for f in range(3):
        rays = lidar.get_lidar_rays(f)
        points = rays['lidar_origins'] + rays['lidar_viewdirs']*rays['lidar_ranges']
        finite = torch.isfinite(points).all(-1) & (rays['lidar_ranges'].squeeze(-1) > 0)
        frames.append(dict(frame=f, points=len(points), invalid_or_zero_range=int((~finite).sum()), static=int(((lidar.flow_classes[rays['lidar_mask']] == 0) & finite).sum())))
    # Waymo frame 0 may carry unknown (-1) flow labels. Do not call it static.
    if not all(r['static'] > 0 for r in frames[1:]):
        raise ValueError('Invalid native LiDAR points')
    # Exercise existing loss gradients and our Z-buffer on CPU, explicitly synthetic.
    xyz = torch.tensor([[.5,.5,2.], [.75,.75,3.]])
    z, counts = sparse_z(xyz, torch.eye(3), torch.eye(4), 2, 2)
    assert z[0,0] == 2 and counts['occupied_pixels'] == 1
    pred = (z+1).requires_grad_()
    loss = DepthLoss(loss_type='l1', normalize=False, use_inverse_depth=False)(pred, z)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    pins = [asset(Path(__file__)), asset(Path(__file__).with_name('run_smoke.sh'))]
    pins += [asset(Path(x)) for x in [sys.modules[WaymoLiDARSource.__module__].__file__, sys.modules[DepthLoss.__module__].__file__, sys.modules[project_points_to_image.__module__].__file__]]
    pins += [asset(Path(spec.source['checkpoint'])), asset(Path(spec.source['source_config']))]
    native = Path(spec.source['data_dir'])
    pins += [asset(native/'lidar'/f'{f:03d}.bin') for f in range(3)]
    pins += [asset(native/'ego_pose'/f'{f:03d}.txt') for f in range(3)]
    pins += [asset(native/'images'/'001_0.jpg'), asset(ROOT/'code/HUGSIM/utils/loss_utils.py'),
             asset(ROOT/'integrations/novel-view-distillation/framework.py')]
    plan = dict(schema='native_lidar_reuse_smoke_v1', scene=551, manifest=resolution['resolved_manifest']['path'],
                frames=frames, samples=[[1,0]], updates_per_arm=1, trainable=['Background._means','Background._features_dc','RoadNodes._means','RoadNodes._features_dc'],
                learning_rates=dict(_means=1e-5, _features_dc=1e-4), seed=0,
                rgb_weights=[float(cfg.trainer.losses.rgb.w), float(cfg.trainer.losses.ssim.w)],
                depth=OmegaConf.to_container(cfg.trainer.losses.depth, resolve=True),
                source_pins=pins, observation_pointcloud_enabled=False, decision_allow_pointcloud=False,
                source_checkpoint_already_lidar_supervised=True, cpu_projection_and_leaf_gradient_passed=True)
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('Plan differs; use a fresh output directory')
    write(out/'plan.json', plan)
    return plan


def validate(out):
    plan = read(out/'plan.json')
    for p in plan['source_pins']:
        if sha(p['path']) != p['sha256']:
            raise ValueError('Frozen smoke source/asset changed: '+p['path'])
    return plan


def load_backend(plan):
    from scene_api import SceneSpec
    from sensor_backend import ClosedLoopFrameworkBackend
    sys.path.insert(0, str(ROOT/'integrations/novel-view-distillation'))
    from framework import Renderer, align_trainer_device
    spec = SceneSpec.read(plan['manifest'])
    backend = ClosedLoopFrameworkBackend(spec)
    align_trainer_device(backend.trainer, torch.device('cuda'))
    backend.trainer.set_eval()
    owner = SimpleNamespace(backend=backend, spec=spec, torch=torch, trainer=backend.trainer)
    return backend, owner, Renderer, align_trainer_device


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def work(out, plan, arm, reload_only=False):
    folder = out/arm
    if not reload_only:
        folder.mkdir(exist_ok=False)
    backend, owner, renderer, align = load_backend(plan)
    try:
        trainer = backend.trainer
        source = owner.spec.source
        selected = {}
        for model in [trainer, *trainer.models.values()]:
            for param in model.parameters():
                param.requires_grad_(False)
        for key in plan['trainable']:
            name, field = key.split('.')
            param = getattr(trainer.models[name], field)
            param.requires_grad_(not reload_only)
            selected[key] = param
        frame, camera = plan['samples'][0]
        poses = Path(source['data_dir'])/'ego_pose'
        ego = (np.linalg.inv(np.loadtxt(poses/'000.txt')) @ np.loadtxt(poses/f'{frame:03d}.txt')).astype(np.float32)
        if reload_only:
            receipt = read(folder/'receipt.json')
            if sha(folder/'checkpoint_final.pth') != receipt['checkpoint']['sha256']:
                raise ValueError('Smoke checkpoint changed')
            trainer.resume_from_checkpoint(str(folder/'checkpoint_final.pth'), load_only_model=True)
            align(trainer, torch.device('cuda'))
            trainer.set_eval()
        data = renderer.frame(owner, ego, frame, camera)
        if reload_only:
            with torch.no_grad():
                rgb = renderer.rgb(owner, data)['rgb'].detach().cpu().numpy()
            previous = np.load(folder/'post_update_rgb.npy')
            error = float(np.max(np.abs(rgb-previous)))
            if error > 1e-5:
                raise ValueError('Reload render differs: '+str(error))
            state = trainer.models
            for key, digest in receipt['selected_tensor_sha256'].items():
                name, field = key.split('.')
                if tensor_sha(getattr(state[name], field)) != digest:
                    raise ValueError('Reload tensor differs: '+key)
            write(folder/'reload.json', dict(passed=True, fresh_gpu_render=True, rgb_max_abs_error=error, selected_tensors_exact=True))
            return
        # Use existing HUGSIM RGB leaf losses, not its incompatible optimizer.
        module_spec = importlib.util.spec_from_file_location('exp1_native_rgb_losses', ROOT/'code/HUGSIM/utils/loss_utils.py')
        losses = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(losses)
        optim = torch.optim.Adam([dict(params=[v], lr=plan['learning_rates'][k.split('.')[1]]) for k,v in selected.items()])
        before = {k:tensor_sha(v) for k,v in selected.items()}
        target, _, _ = renderer.original(owner, frame, camera)
        target = torch.as_tensor(target.copy(), device='cuda', dtype=torch.float32)/255.
        result = renderer.rgb(owner, data)
        rgb = plan['rgb_weights'][0]*losses.l1_loss(result['rgb'], target)
        rgb = rgb+plan['rgb_weights'][1]*(1-losses.ssim(result['rgb'].permute(2,0,1), target.permute(2,0,1)))
        rgb_grads = torch.autograd.grad(rgb, list(selected.values()), retain_graph=True, allow_unused=True)
        rgb_magnitude = sum(float(g.detach().abs().sum()) for g in rgb_grads if g is not None)
        if not np.isfinite(rgb_magnitude) or rgb_magnitude <= 0:
            raise ValueError('RGB has no finite nonzero trainable-parameter gradient')
        total = rgb
        stats = dict(arm=arm, enable_lidar=arm=='B', rgb_loss=float(rgb.detach()), rgb_grad_l1=rgb_magnitude, depth_loss=None,
                     depth_geometry_grad_l1=None, lidar_loader_constructed=False, decision_model_invoked=False,
                     observation_pointcloud_enabled=False, updates=1, scene_frame=frame, camera_id=camera)
        if arm == 'B':
            lidar = native_source(source)
            rays = lidar.get_lidar_rays(frame)
            xyz = rays['lidar_origins']+rays['lidar_viewdirs']*rays['lidar_ranges']
            xyz = xyz[lidar.flow_classes[rays['lidar_mask']] == 0].cuda()
            gt, projected = sparse_z(xyz, data['cam_infos']['intrinsics'], data['cam_infos']['camera_to_world'], *result['rgb'].shape[:2])
            cfg = plan['depth']
            depth = DepthLoss(loss_type=cfg['loss_type'], normalize=cfg['normalize'], use_inverse_depth=cfg['inverse_depth'])(result['depth'], gt)
            geometry = [v for k,v in selected.items() if k.endswith('._means')]
            gradients = torch.autograd.grad(depth, geometry, retain_graph=True, allow_unused=True)
            magnitude = sum(float(g.detach().abs().sum()) for g in gradients if g is not None)
            if not np.isfinite(magnitude) or magnitude <= 0:
                raise ValueError('Native depth loss has no finite nonzero static-geometry gradient')
            total = total+cfg['w']*depth
            stats.update(depth_loss=float(depth.detach()), depth_geometry_grad_l1=magnitude, lidar_loader_constructed=True, projection=projected)
        if not torch.isfinite(total):
            raise ValueError('Nonfinite loss')
        total.backward()
        for key,param in selected.items():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise ValueError('Nonfinite gradient: '+key)
        optim.step()
        changed = [k for k,v in selected.items() if before[k] != tensor_sha(v)]
        if not changed:
            raise ValueError('No actual parameter update')
        # Preserve the entire parent schema, including parked LPIPS and PBR fields.
        # Only the explicitly trainable tensors are replaced; native reload verifies it.
        checkpoint = torch.load(source['checkpoint'], map_location='cpu', mmap=True)
        for key,param in selected.items():
            name,field = key.split('.')
            checkpoint['models'][name][field] = param.detach().cpu().clone()
        torch.save(checkpoint, folder/'checkpoint_final.pth')
        del checkpoint
        with torch.no_grad():
            after = renderer.rgb(owner, data)['rgb'].detach().cpu().numpy()
        np.save(folder/'post_update_rgb.npy', after)
        stats.update(changed_parameters=changed, selected_tensor_sha256={k:tensor_sha(v) for k,v in selected.items()},
                     checkpoint=asset(folder/'checkpoint_final.pth'), purpose='One-step gradient/save/reload smoke, not quality evaluation')
        write(folder/'receipt.json', stats)
        print(stats, flush=True)
    finally:
        backend.close()
        import gc
        del owner, backend
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check','grad-save','reload'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-id', default='0')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'check':
        print(prepare(out))
        return
    plan = validate(out)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; GPU smoke not executed')
    lock_path = ROOT/'outputs/gpu_test_service/worker.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (lock_path.parent/'STOP').exists():
            raise RuntimeError('GPU service STOP is present')
        probe = subprocess.run(['nvidia-smi','-i',args.gpu_id,'--query-compute-apps=pid','--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        if any(p.strip() and p.strip()!=str(os.getpid()) for p in probe.stdout.splitlines()):
            raise RuntimeError('GPU occupied: '+probe.stdout)
        for arm in ['A','B']:
            torch.manual_seed(plan['seed'])
            np.random.seed(plan['seed'])
            work(out, plan, arm, reload_only=args.stage=='reload')
        validate(out)
        if args.stage == 'reload':
            a,b = [read(out/x/'receipt.json') for x in ['A','B']]
            distinct = a['selected_tensor_sha256'] != b['selected_tensor_sha256']
            write(out/'summary.json', dict(reload_passed=True, actual_parameter_difference=distinct,
                quality_certified=False, full_training_executed=False, decision_model_invoked=False))
            if not distinct:
                raise ValueError('Arms have identical selected tensors; no effective ablation demonstrated')


if __name__ == '__main__':
    main()
