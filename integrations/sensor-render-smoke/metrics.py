"""Post-hoc image/geometry metrics, independent of rendering and driving."""
import math
import pickle
import numpy as np
from skimage.metrics import structural_similarity


def image_metrics(pred, target, lpips=None):
    if pred.shape != target.shape or pred.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError('Expected same-sized uint8 RGB pairs')
    a, b = pred.astype(np.float32)/255., target.astype(np.float32)/255.
    mse = float(np.mean((a.astype(np.float64)-b)**2))
    return dict(psnr_db=None if mse==0 else -10*math.log10(mse),
        psnr_infinite=mse==0, ssim=float(structural_similarity(a,b,data_range=1.,channel_axis=2,
            gaussian_weights=True,sigma=1.5,use_sample_covariance=False)),
        lpips=None if lpips is None else lpips.compute(a,b), mse=mse)


class CheckpointLPIPS:
    """Reuse full frozen LPIPS-Alex parameters from the scene checkpoint.

    No backbone downloads and no random weights participate in measurement:
    initialization is followed by a strict load of every parameter and buffer.
    """
    def __init__(self, checkpoint):
        import torch
        from torchmetrics.functional.image.lpips import _LPIPS
        self.torch=torch
        loader_fallback=None
        try:container=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
        except pickle.UnpicklingError as exc:
            # This tool only accepts the repository's trusted historical scene
            # checkpoint. Its optimizer metadata includes legacy NumPy scalars.
            loader_fallback=repr(exc)
            container=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        states=([('root',container)] if any(str(k).startswith('lpips.net.') for k in container) else [])
        states += [(name,value) for name,value in container.items() if isinstance(value,dict)
                and any(str(k).startswith('lpips.net.') for k in value)]
        if len(states)!=1:
            raise ValueError('Expected one complete LPIPS state in checkpoint; found '+str([s[0] for s in states]))
        container_key,state=states[0]
        weights={k[len('lpips.net.'):]:v for k,v in state.items() if k.startswith('lpips.net.')}
        self.model=_LPIPS(pretrained=False,net='alex',pnet_rand=True,eval_mode=True)
        loaded_tensors=len(weights)
        # torchmetrics marks these two standard normalization buffers as
        # non-persistent; older LPIPS checkpoints persist them. Load and verify
        # them explicitly, then require a strict match for the entire remainder.
        buffer_checks={}
        for key in ('shift','scale'):
            name='scaling_layer.'+key
            value=weights.pop(name)
            target=getattr(self.model.scaling_layer,key)
            if target.shape!=value.shape:raise ValueError('LPIPS normalization buffer shape mismatch')
            target.copy_(value)
            buffer_checks[name]=bool(torch.equal(target,value))
        if not all(buffer_checks.values()):raise ValueError('LPIPS normalization buffer load failed')
        self.model.load_state_dict(weights,strict=True)
        self.model.eval().requires_grad_(False)
        self.provenance=dict(implementation='torchmetrics.functional.image.lpips._LPIPS',network='alex',
            checkpoint=str(checkpoint),checkpoint_container=container_key,loaded_tensors=loaded_tensors,strict_load=True,normalization_buffers=buffer_checks,
            network_download=False,checkpoint_loader_fallback=loader_fallback,input_range='RGB [0,1] normalized to [-1,1] by LPIPS',resize=False)
        # Test the loaded implementation, not an assumed analytic zero.
        with torch.inference_mode():
            x=torch.linspace(0,1,3*64*64).reshape(1,3,64,64)
            self.provenance['identity_test']=float(self.model(x,x,normalize=True).item())
        if abs(self.provenance['identity_test'])>1e-7:
            raise ValueError('Loaded LPIPS failed identity self-check')

    def compute(self,a,b):
        torch=self.torch
        x=torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1))).unsqueeze(0)
        y=torch.from_numpy(np.ascontiguousarray(b.transpose(2,0,1))).unsqueeze(0)
        with torch.inference_mode():
            return float(self.model(x,y,normalize=True).item())


def alignment(points_sensor,sensor_world,camera_world,k,depth,alpha,minimum_opacity=.9):
    """Independent cube scan projected into a native camera expected-depth image.

    This is cross-render geometric consistency, NOT distance to measured LiDAR.
    No residual-based rejection hides occlusions or mixed-depth failures.
    """
    xyz=np.asarray(points_sensor)@sensor_world[:3,:3].T+sensor_world[:3,3]
    inv=np.linalg.inv(camera_world)
    local=xyz@inv[:3,:3].T+inv[:3,3]
    ids=np.flatnonzero(np.isfinite(local).all(1)&(local[:,2]>.01))
    local=local[ids]
    projected=local@k.T
    uv=np.rint(projected[:,:2]/projected[:,2,None]).astype(int)
    h,w=depth.shape
    inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    ids,local,uv=ids[inside],local[inside],uv[inside]
    d=depth[uv[:,1],uv[:,0]];a=alpha[uv[:,1],uv[:,0]]
    good=np.isfinite(d)&(d>0)&np.isfinite(a)&(a>=minimum_opacity)
    ids,local,uv,d=ids[good],local[good],uv[good],d[good]
    diff=local[:,2]-d
    if not len(diff):
        return dict(projected_points=0,camera_z_mae_m=None,camera_z_rmse_m=None,camera_z_median_abs_m=None,camera_z_p95_abs_m=None),uv,np.zeros(0)
    return dict(projected_points=len(diff),camera_z_mae_m=float(np.abs(diff).mean()),
        camera_z_rmse_m=float(np.sqrt(np.mean(diff**2))),camera_z_median_abs_m=float(np.median(np.abs(diff))),
        camera_z_p95_abs_m=float(np.percentile(np.abs(diff),95)),
        within_025m_fraction=float(np.mean(np.abs(diff)<=.25))),uv,np.abs(diff)


def sync_checks(camera_context,scan_receipt,scan_data,expected_pose):
    expected_world=expected_pose@np.asarray(scan_receipt['sensor_to_ego'])
    errors=dict(source_timestamp_error_s=abs(camera_context['source_timestamp_s']-scan_receipt['source_timestamp_s']),
        source_frame_error=abs(camera_context['source_frame']-scan_receipt['source_frame']),
        sensor_pose_translation_error_m=float(np.linalg.norm(expected_world[:3,3]-np.asarray(scan_receipt['sensor_to_world'])[:3,3])),
        sensor_pose_matrix_max_error=float(np.max(np.abs(expected_world-np.asarray(scan_receipt['sensor_to_world'])))),
        npz_sensor_pose_max_error=float(np.max(np.abs(scan_data['sensor_to_world']-np.asarray(scan_receipt['sensor_to_world'])))))
    checks=dict(source_clock=errors['source_timestamp_error_s']<=1e-8 and errors['source_frame_error']==0,
        source_revision=camera_context['revision']==scan_receipt['revision'],
        pose_and_mount=errors['sensor_pose_matrix_max_error']<=1e-6,
        npz_pose=errors['npz_sensor_pose_max_error']<=1e-8,
        npz_clock=int(scan_data['source_frame'])==scan_receipt['source_frame'] and abs(float(scan_data['source_timestamp_s'])-scan_receipt['source_timestamp_s'])<=1e-8,
        side_channel_only=scan_receipt.get('feeds_UniAD') is False and scan_receipt.get('feeds_controller') is False,
        actor_tensor_sharing=bool(scan_receipt.get('shared_actor_tensors')) and all(scan_receipt['shared_actor_tensors'].values()))
    return dict(passed=all(checks.values()),checks=checks,errors=errors,
        interpretation='Metadata/frame consistency only; does not certify geometric accuracy or repair observations')
