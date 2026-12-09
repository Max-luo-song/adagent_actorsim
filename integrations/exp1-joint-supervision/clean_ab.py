"""No-scene-weight initialization: random static SH Gaussians, 6/300-step A/B.

An explicitly limited static-scene control, not the pretrained multi-node PBR
platform. Existing render/loss/save/evaluation functions are reused unchanged.
"""
import argparse
import gc
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import short_ab as study
base = study.base
np,torch,ROOT = base.np,base.torch,base.ROOT


def complete_trainer_config(cfg):
    """Constructor schema only; optional losses do not enter A/B routing."""
    defaults = base.OmegaConf.create(dict(trainer=dict(losses=dict(
        rgb=dict(w=.8),ssim=dict(w=.2),mask=dict(w=0.,opacity_loss_type='bce'),
        depth=None,road=None,affine=None,opacity_entropy=None,
        inverse_depth_smoothness=None,dynamic_region=None))))
    cfg = base.OmegaConf.merge(defaults,cfg)
    losses = cfg.trainer.losses
    if losses.mask is None:
        losses.mask = defaults.trainer.losses.mask
    if losses.mask.opacity_loss_type not in ['bce','safe_bce']:
        raise ValueError('Unsupported trainer.losses.mask.opacity_loss_type')
    if float(losses.mask.w)!=0.:
        raise ValueError('Clean A/B excludes mask supervision; mask.w must be zero')
    if losses.depth is not None:
        losses.depth = base.OmegaConf.merge(dict(w=.01,loss_type='l1',normalize=False,inverse_depth=False),losses.depth)
        if base.OmegaConf.to_container(losses.depth) != dict(w=.01,loss_type='l1',normalize=False,inverse_depth=False):
            raise ValueError('Clean B requires frozen 0.01 L1 DepthLoss without normalization/inversion')
    missing = base.OmegaConf.missing_keys(losses)
    if missing:
        raise ValueError('Missing trainer loss configuration: '+', '.join(sorted(missing)))
    return cfg


def complete_data_config(cfg):
    """Fill optional loader flags and fail once for missing essential inputs.

    The visual YAML predates the runtime Waymo loader's road-mask argument.
    No road masks are needed for this static Background-only experiment.
    """
    defaults = base.OmegaConf.create(dict(data=dict(pixel_source=dict(
        load_road_mask=False,load_sky_mask=False,load_dynamic_mask=False,
        load_objects=False,load_smpl=False,mix_novel_views=False,
        sampler=dict(buffer_downscale=8,buffer_ratio=.5,start_enhance_weight=3)))))
    cfg = base.OmegaConf.merge(defaults,cfg)
    required = ['data_root','dataset','scene_idx','start_timestep','end_timestep','preload_device',
        'pixel_source.type','pixel_source.cameras','pixel_source.downscale_when_loading',
        'pixel_source.downscale','pixel_source.undistort','pixel_source.test_image_stride',
        'lidar_source.type','lidar_source.load_lidar','lidar_source.only_use_top_lidar',
        'lidar_source.lidar_downsample_factor','lidar_source.lidar_percentile']
    missing = [f'data.{key}' for key in required if base.OmegaConf.select(cfg,f'data.{key}') is None]
    # Native loader accesses these fields directly, but None is a valid value
    # meaning "no truncation", so check presence rather than non-nullness.
    if base.OmegaConf.select(cfg,'data.lidar_source') is not None:
        missing += ['data.lidar_source.'+key for key in ['truncated_max_range','truncated_min_range'] if key not in cfg.data.lidar_source]
    missing += sorted(base.OmegaConf.missing_keys(cfg.data))
    if missing:
        raise ValueError('Missing required clean-loader configuration: '+', '.join(sorted(set(missing))))
    for key in ['load_road_mask','load_sky_mask','load_dynamic_mask','load_objects','load_smpl']:
        if type(cfg.data.pixel_source[key]) is not bool:
            raise ValueError('Expected boolean data.pixel_source.'+key)
    pixel = cfg.data.pixel_source
    if list(pixel.cameras)!=[0,1,2] or len(pixel.downscale_when_loading)!=3:
        raise ValueError('Clean scene551 requires the frozen three-camera calibration')
    if cfg.data.lidar_source.load_lidar or pixel.load_objects or pixel.load_smpl:
        raise ValueError('Clean image backend forbids LiDAR/object/SMPL initialization')
    return cfg


def check_config(out):
    """Exercise both actual Waymo camera loader entry points on CPU."""
    from datasets.driving_dataset_novel_view import DrivingDatasetNovelView
    root = base.read(out/'clean_protocol.json')
    cfg = complete_data_config(base.OmegaConf.load(root['config']))
    cfg.data.preload_device = 'cpu'
    def forbidden(*args,**kwargs):
        raise RuntimeError('CPU clean-loader check attempted to construct LiDAR')
    with patch.object(base.WaymoLiDARSource,'__init__',forbidden):
        dataset = DrivingDatasetNovelView(cfg.data)
        cameras = dataset.load_specified_cameras([0,1,2],[2,2,2])
        if dataset.lidar_source is not None or len(cameras)!=3:
            raise ValueError('Unexpected clean dataset sources')
        result = dict(passed=True,device='cpu',frames=dataset.num_img_timesteps,
            cameras=list(cameras),load_road_mask=cfg.data.pixel_source.load_road_mask,
            lidar_constructor_guard_enforced=True,lidar_source_is_none=True,
            scene_checkpoint_loaded=False,training_executed=False,
            raw_config_has_load_road_mask=base.OmegaConf.select(base.OmegaConf.load(root['config']),'data.pixel_source.load_road_mask') is not None)
    base.write(out/'loader_config_check.json',result)
    print(result,flush=True)


def check_trainer(out):
    """Actual MultiTrainer construction on CPU; no rendering or optimization.

    Upstream EnvLight hardcodes its coordinate-conversion constant to CUDA.
    Redirect just that tensor allocation during this CPU check, never in GPU
    execution. Everything including _init_losses runs through the real classes.
    """
    from models.trainers.scene_graph import MultiTrainer
    root = base.read(out/'clean_protocol.json')
    cfg = complete_trainer_config(complete_data_config(base.OmegaConf.load(root['config'])))
    seed = np.load(root['seed_file'])
    original_tensor = torch.tensor
    redirected = []
    def cpu_tensor(*args,**kwargs):
        if str(kwargs.get('device','')).startswith('cuda'):
            redirected.append(str(kwargs['device']))
            kwargs['device'] = 'cpu'
        return original_tensor(*args,**kwargs)
    def forbidden(*args,**kwargs):
        raise RuntimeError('Trainer check attempted to construct LiDAR')
    with patch.object(torch,'tensor',cpu_tensor), patch.object(base.WaymoLiDARSource,'__init__',forbidden):
        trainer = MultiTrainer(**cfg.trainer,num_timesteps=199,model_config=cfg.model,
            num_train_images=179*3,num_full_images=199*3,test_set_indices=list(range(10,199,10)),
            scene_aabb=torch.from_numpy(seed['aabb']),device=torch.device('cpu'))
        if set(trainer.models)!={'Background','Sky','Affine'} or trainer.sky_opacity_loss_fn is None or trainer.depth_loss_fn is None:
            raise ValueError('Incomplete native trainer/loss construction')
        trainer.losses_dict.depth = None
        trainer._init_losses()
        if trainer.depth_loss_fn is not None:
            raise ValueError('Explicit no-depth constructor mode failed')
    result = dict(passed=True,device='cpu',native_MultiTrainer_constructed=True,
        models=list(trainer.models),mask_opacity_loss_type=cfg.trainer.losses.mask.opacity_loss_type,
        mask_weight=float(cfg.trainer.losses.mask.w),depth_enabled_and_disabled_initializers_passed=True,
        sky_constant_cuda_to_cpu_redirects=len(redirected),gpu_forward_verified=False,
        scene_checkpoint_loaded=False,lidar_constructor_guard_enforced=True,training_executed=False)
    base.write(out/'trainer_config_check.json',result)
    print(result,flush=True)


def audit(out):
    # Reuse validated calibration, split, loader and metrics checks; this does
    # not use the old scene tensors for the new initialization.
    study.prepare(out/'reference_audit',study.DEFAULT_SMOKE)
    reference = base.read(out/'reference_audit/protocol.json')
    cfg = base.OmegaConf.load(base.F/'configs/omnire_visual.yaml')
    data_cfg = base.OmegaConf.load(base.F/'configs/datasets/waymo/3cams.yaml')
    cfg = base.OmegaConf.merge(cfg,data_cfg)
    cfg.data.data_root = str(Path(reference['source']['data_dir']).parent)
    cfg.data.scene_idx = 551
    cfg.data.pixel_source.test_image_stride = 10
    cfg.data.pixel_source.load_objects = False
    cfg.data.pixel_source.load_smpl = False
    cfg.data.lidar_source.load_lidar = False
    cfg = complete_data_config(cfg)
    cfg.model = base.OmegaConf.create({k:base.OmegaConf.to_container(cfg.model[k],resolve=True) for k in ['Background','Sky','Affine']})
    cfg.model.Background.init = {}
    cfg.trainer.gaussian_ctrl_general_cfg.sh_degree = 0
    cfg.model.Sky.params.resolution = 32
    cfg.trainer.losses = base.OmegaConf.create(dict(rgb=dict(w=.8),ssim=dict(w=.2),depth=reference['depth']))
    cfg = complete_trainer_config(cfg)
    config = out/'clean_config.yaml'
    if config.exists():
        if base.OmegaConf.to_container(base.OmegaConf.load(config))!=base.OmegaConf.to_container(cfg):
            raise ValueError('Existing clean configuration differs')
    else:
        base.OmegaConf.save(cfg,config)
    # AABB depends only on training ego poses plus generic fixed margins.
    centres = np.stack([study.ego_pose(reference['source']['data_dir'],f)[:3,3] for f in reference['train_frames']])
    lo = centres.min(0)-np.array([40.,40.,5.])
    hi = centres.max(0)+np.array([40.,40.,20.])
    rng = np.random.default_rng(20261124)
    xyz = rng.uniform(lo,hi,(30000,3)).astype(np.float32)
    colors = rng.uniform(.3,.7,(30000,3)).astype(np.float32)
    seed_file = out/'random_seed.npz'
    if seed_file.exists():
        existing = np.load(seed_file)
        if not np.array_equal(existing['xyz'],xyz) or not np.array_equal(existing['colors'],colors):
            raise ValueError('Existing random initialization differs')
    else:
        np.savez_compressed(seed_file,xyz=xyz,colors=colors,aabb=np.stack([lo,hi]).astype(np.float32))
    # Extract ONLY the fixed perceptual metric. Never put old scene tensors into
    # the new Gaussian checkpoint. LPIPS is evaluation-only, not a training loss.
    metric_path = out/'lpips_metric_only.pth'
    if not metric_path.exists():
        parent = torch.load(reference['parent_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
        weights = {k:v for k,v in parent.items() if k.startswith('lpips.net.')}
        if len(weights)!=22:
            raise ValueError('Expected the already validated 22 LPIPS-only tensors')
        torch.save(weights,metric_path)
        del weights,parent
    from metrics import CheckpointLPIPS
    metric = CheckpointLPIPS(metric_path)
    samples = [[int(f),c] for f in np.random.default_rng(0).permutation(reference['train_frames']) for c in [0,1,2]][:300]
    files = [Path(__file__),Path(__file__).with_name('run_clean_ab.sh'),config,seed_file,metric_path]
    native = Path(reference['source']['data_dir'])
    for f in set(f for f,c in samples):
        files += [native/'ego_pose'/f'{f:03d}.txt',native/'lidar'/f'{f:03d}.bin']
        files += [native/'images'/f'{f:03d}_{c}.jpg' for c in [0,1,2]]
    pins = reference['pins']+[base.asset(p) for p in dict.fromkeys(files)]
    root_plan = dict(schema='clean_random_static_sh_ab_v1',pins=pins,config=str(config.resolve()),seed=0,
        seed_file=str(seed_file.resolve()),metric_checkpoint=str(metric_path.resolve()),
        metric_provenance=metric.provenance,source_scene_weights_loaded=False,
        initialization='30000 random positions/colors; AABB from training camera-rig poses + fixed margins',
        scene_models=['Background','Sky','Affine'],pbr=False,dynamic_actors=False,
        permitted_non_image_metadata=['camera calibration','recorded camera-rig ego poses'],
        inference_pointcloud=False,decision_model_invoked=False,
        limitation='Undertrained static SH control; no learned actors/road/PBR; full-image scores include dynamic regions; not the complete platform or full HUGSIM reproduction')
    plans = {}
    for phase,count in [('pilot',6),('short',300)]:
        plan = dict(reference)
        plan.update(parent_checkpoint=str((out/'initialization/checkpoint_final.pth').resolve()),
            short_steps=count,training_samples=samples[:count],
            source=dict(reference['source'],source_config=str(config.resolve()),
                        checkpoint=str((out/'initialization/checkpoint_final.pth').resolve())),
            trainable=['Background.'+x for x in ['_means','_features_dc','_scales','_opacities','_quats']],
            learning_rates=dict(_means=.00016,_features_dc=.0025,_scales=.001,_opacities=.005,_quats=.001),
            metric_checkpoint=str(metric_path.resolve()),pins=pins,
            initialization_lineage=root_plan['initialization'],
            interpretation='Shared fresh random static SH initialization, zero LiDAR scene-training history; RGB-only vs RGB+0.01*real-LiDAR DepthLoss; limited same-scene short-run control')
        if phase=='pilot':
            plan.update(test_samples=[[f,c] for f in [10,90,170] for c in [0,1,2]],novel_samples=[])
        plans[phase] = plan
    for path,record in [(out/'clean_protocol.json',root_plan)]+[(out/phase/'protocol.json',record) for phase,record in plans.items()]:
        if path.exists() and base.read(path)!=record:
            raise ValueError('Frozen clean protocol differs; choose a new output')
        base.write(path,record)
    base.write(out/'audit.json',dict(passed=True,cuda_available=torch.cuda.is_available(),
        scene_weights_loaded_for_initialization=False,random_points=len(xyz),pilot_steps_per_arm=6,
        short_steps_per_arm=300,pilot_test_views=9,short_test_views=57,gpu_training_executed=False,
        old_checkpoint_use='Hash/provenance and LPIPS-only extraction; no scene tensors used in initialization',
        plan=str((out/'clean_protocol.json').resolve())))
    print(base.read(out/'audit.json'),flush=True)


def factory(plan,fresh=False):
    from datasets.driving_dataset_novel_view import DrivingDatasetNovelView
    from models.trainers.scene_graph import MultiTrainer
    from framework import Renderer,align_trainer_device
    cfg = complete_trainer_config(complete_data_config(base.OmegaConf.load(plan['source']['source_config'])))
    dataset = DrivingDatasetNovelView(cfg.data)
    if dataset.lidar_source is not None:
        raise ValueError('Clean image loader unexpectedly constructed LiDAR')
    cameras = dataset.load_specified_cameras([0,1,2],[2,2,2])
    seed = np.load(Path(plan['parent_checkpoint']).parents[1]/'random_seed.npz')
    trainer = MultiTrainer(**cfg.trainer,num_timesteps=199,model_config=cfg.model,
        num_train_images=179*3,num_full_images=199*3,test_set_indices=plan['test_frames'],
        scene_aabb=torch.from_numpy(seed['aabb']).cuda(),device=torch.device('cuda'))
    if fresh:
        trainer.models['Background'].create_from_pcd(torch.from_numpy(seed['xyz']).cuda(),torch.from_numpy(seed['colors']).cuda())
    else:
        trainer.resume_from_checkpoint(plan['parent_checkpoint'],load_only_model=True)
    align_trainer_device(trainer,torch.device('cuda'))
    trainer.set_eval()
    # Renderer.frame only needs this metadata, not the historical weights.
    spec = SimpleNamespace(frames=199,source=dict(plan['source'],checkpoint=plan['parent_checkpoint']))
    backend = SimpleNamespace(dataset=dataset,cameras_data=cameras,trainer=trainer)
    def close():
        backend.dataset=None
        backend.cameras_data=None
        backend.trainer=None
    backend.close=close
    owner = SimpleNamespace(backend=backend,trainer=trainer,torch=torch,spec=spec)
    return backend,owner,Renderer,align_trainer_device


def initialize(out,plan):
    folder = out/'initialization'
    if (folder/'receipt.json').exists():
        study.verify_pins([base.read(folder/'receipt.json')['checkpoint']])
        print('Reuse verified clean initialization',flush=True)
        return
    folder.mkdir(exist_ok=False)
    torch.manual_seed(0)
    backend,owner,renderer,align = factory(plan,fresh=True)
    try:
        if set(backend.trainer.models)!=set(['Background','Sky','Affine']):
            raise ValueError('Unexpected scene models')
        backend.trainer.save_checkpoint(str(folder),save_only_model=True,is_final=True)
        # Verify same native loader can reconstruct every model before forking.
        backend.trainer.resume_from_checkpoint(str(folder/'checkpoint_final.pth'),load_only_model=True)
        align(backend.trainer,torch.device('cuda'))
        base.write(folder/'receipt.json',dict(checkpoint=base.asset(folder/'checkpoint_final.pth'),
            source_scene_weights_loaded=False,lidar_loader_constructed=False,optimizer_updates=0,
            gaussian_initialization='random_seed.npz',models=['Background','Sky','Affine'],native_reload_passed=True))
    finally:
        backend.close()


def execute(out,phase,do_evaluate):
    plan = study.load_plan(out/phase)
    initial = base.read(out/'initialization/receipt.json')
    study.verify_pins([initial['checkpoint']])
    # Both overrides are private to this standalone process. Frozen shared
    # modules on disk are unchanged. Only backend creation/metric source differ.
    base.load_backend = factory
    import metrics
    original = metrics.CheckpointLPIPS
    class MetricOnly(original):
        def __init__(self,unused_scene_checkpoint):
            super().__init__(plan['metric_checkpoint'])
    metrics.CheckpointLPIPS = MetricOnly
    for arm in ['A','B']:
        torch.manual_seed(0)
        np.random.seed(0)
        if do_evaluate:
            study.evaluate_arm(out/phase,plan,arm)
        else:
            def forbidden(*unused,**kwargs):
                raise RuntimeError('A-arm LiDAR loader isolation violated')
            guard = patch.object(base.WaymoLiDARSource,'__init__',forbidden) if arm=='A' else nullcontext()
            with guard:
                study.train_arm(out/phase,plan,'short',arm)
        gc.collect()
        torch.cuda.empty_cache()
    if do_evaluate:
        study.summarize(out/phase,plan)
        report = out/phase/'REPORT.md'
        content = report.read_text().replace('60 identical scheduled updates',f'{plan["short_steps"]} identical scheduled updates')
        content += '\nLIMITATION: static SH model with random initialization; no pretrained PBR, road or actor tensors. Full-image measurements include unmodelled dynamic content. Pilot views are exploratory, not sealed validation. No minimum improvement is required and hyperparameters are not tuned on these scores.\n'
        report.write_text(content)
    else:
        a,b = [base.read(out/phase/'short'/arm/'receipt.json') for arm in ['A','B']]
        if a['initial_tensor_sha256']!=b['initial_tensor_sha256'] or a['steps']!=b['steps']:
            raise ValueError('Arms have mismatched initial state/budgets')
        base.write(out/phase/'pair.json',dict(passed=True,steps_per_arm=a['steps'],same_initial_selected_tensors=True,
            clean_initialization_checkpoint=initial['checkpoint'],A_lidar_constructor_guard_enforced=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit','check-config','check-trainer','initialize','pilot','evaluate-pilot','short','evaluate'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-id',default='0')
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=='audit':
        audit(out)
        check_config(out)
        check_trainer(out)
        return
    if args.stage=='check-config':
        check_config(out)
        return
    if args.stage=='check-trainer':
        check_trainer(out)
        return
    root = base.read(out/'clean_protocol.json')
    study.verify_pins(root['pins'])
    # Import the existing differentiable adapter without constructing its old
    # checkpoint-backed Renderer constructor.
    base.sys.path.insert(0,str(ROOT/'integrations/novel-view-distillation'))
    with study.gpu_guard(args.gpu_id):
        if args.stage=='initialize':
            initialize(out,study.load_plan(out/'short'))
        else:
            phase = 'pilot' if 'pilot' in args.stage else 'short'
            if phase=='short':
                if not base.read(out/'pilot/pair.json')['passed']:
                    raise ValueError('Complete matched pilot first')
            execute(out,phase,args.stage.startswith('evaluate'))
        study.verify_pins(root['pins'])


if __name__=='__main__':
    main()
