"""Reuse frozen native loaders/renderers/optimizers without changing their files."""
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import support as io

OLD_CODE=io.ROOT/'integrations/exp1-joint-supervision'
sys.path.insert(0,str(OLD_CODE))
import short_ab as study
base=study.base
np,torch=base.np,base.torch
spec=importlib.util.spec_from_file_location('_reference_clean_ab',OLD_CODE/'clean_ab.py')
clean=importlib.util.module_from_spec(spec);spec.loader.exec_module(clean)
# Legacy configure() selects a historical extension cache. New work must not
# write builds into archived experiment directories.
os.environ['TORCH_EXTENSIONS_DIR']=str(io.ROOT/'outputs/paper_ablation_suite/extensions'/os.environ.get('CUDA_VISIBLE_DEVICES','cpu'))
sys.path.insert(0,str(io.ROOT/'integrations/novel-view-distillation'))
from framework import Renderer,align_trainer_device
from metrics import CheckpointLPIPS

def clean_factory(plan,fresh=False):
    from datasets.driving_dataset_novel_view import DrivingDatasetNovelView
    from models.trainers.scene_graph import MultiTrainer
    cfg=clean.complete_trainer_config(clean.complete_data_config(base.OmegaConf.load(plan['source']['source_config'])))
    dataset=DrivingDatasetNovelView(cfg.data)
    if dataset.lidar_source is not None:raise RuntimeError('Unexpected online LiDAR loader')
    n=plan['num_frames'];cameras=dataset.load_specified_cameras([0,1,2],[2,2,2])
    if dataset.num_img_timesteps!=n:raise ValueError('Source clock changed')
    seed=np.load(plan['seed_file'])
    trainer=MultiTrainer(**cfg.trainer,num_timesteps=n,model_config=cfg.model,
        num_train_images=len(plan['train_frames'])*3,num_full_images=n*3,test_set_indices=plan['test_frames'],
        scene_aabb=torch.from_numpy(seed['aabb']).cuda(),device=torch.device('cuda'))
    if fresh:trainer.models['Background'].create_from_pcd(torch.from_numpy(seed['xyz']).cuda(),torch.from_numpy(seed['colors']).cuda())
    else:trainer.resume_from_checkpoint(plan['parent_checkpoint'],load_only_model=True)
    align_trainer_device(trainer,torch.device('cuda'));trainer.set_eval()
    backend=SimpleNamespace(trainer=trainer,dataset=dataset,cameras_data=cameras)
    def close():backend.trainer=None;backend.dataset=None;backend.cameras_data=None
    backend.close=close
    owner=SimpleNamespace(backend=backend,trainer=trainer,torch=torch,spec=SimpleNamespace(frames=n,source=plan['source']))
    return backend,owner,Renderer,align_trainer_device

def metric_models(path,device='cuda'):
    result=CheckpointLPIPS(path);result.model.to(device);return result

def lpips_value(model,pred,target):
    device=next(model.model.parameters()).device
    def tensor(a):return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1))).float()[None].to(device)/255.
    with torch.inference_mode():return float(model.model(tensor(pred),tensor(target),normalize=True))

def configure_clean(plan):
    base.load_backend=clean_factory
    import metrics
    class FixedMetric(CheckpointLPIPS):
        def __init__(self,unused):super().__init__(plan['metric_checkpoint'])
    metrics.CheckpointLPIPS=FixedMetric

def fid_features_model(path,device='cuda'):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    return FeatureExtractorInceptionV3('inception-v3-compat',['2048'],feature_extractor_weights_path=str(path)).to(device).eval()

def fid_features(model,image):
    device=next(model.parameters()).device
    x=torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1)))[None].to(device)
    with torch.inference_mode():return model(x)[0][0].cpu().double().numpy()

def fid_low_rank(x,y):
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if len(x)<2 or len(y)<2 or x.shape[1]!=y.shape[1]:raise ValueError('Invalid FID feature sets')
    difference=((x.mean(0)-y.mean(0))**2).sum()
    a=(x-x.mean(0))/np.sqrt(len(x)-1);b=(y-y.mean(0))/np.sqrt(len(y)-1)
    value=float(difference+(a*a).sum()+(b*b).sum()-2*np.linalg.svd(a@b.T,compute_uv=False).sum())
    if value < -1e-6:raise ValueError('Negative FID numerical failure')
    return max(value,0.)
