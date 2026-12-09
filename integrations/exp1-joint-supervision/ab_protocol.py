"""CPU-only frozen sampling and measurement protocol; no renderer imports."""
import numpy as np


def protocol():
    test = list(range(10, 199, 10))
    train = [f for f in range(1, 199) if f not in test]
    order = np.random.default_rng(0).permutation(train).tolist()
    schedule = [[f, c] for f in order for c in [0, 1, 2]][:60]
    return dict(train_frames=train, excluded_frames=[0], test_frames=test,
                prior_diagnostic_test_frames=[10,30,50],
                training_samples=schedule, pilot_steps=6, short_steps=60,
                test_samples=[[f,c] for f in test for c in [0,1,2]],
                novel_samples=[[f,c,y] for f in [50,100,150] for y in [-.5,.5] for c in [0,1,2]],
                novel_pose='ego_pose @ translation(0, ego_left_m, 0); orientation unchanged',
                novel_rgb_ground_truth_available=False, novel_geometry_ground_truth_available=False,
                roi_xyxy_normalized=[.35,.4,.65,.75], wall_seconds_per_arm=1800,
                depth_reference='single-frame measured Waymo LiDAR label=0, same render K, nearest positive camera-Z',
                depth_reference_range_m=[.01,80.], depth_bands_m=[[.01,20.],[20.,40.],[40.,80.]],
                depth_prediction_mask='No alpha/residual clipping; all finite predicted depths on fixed GT support; nonfinite is failure',
                rgb_metrics='uint8 RGB, PSNR, Gaussian-window SSIM, strict checkpoint LPIPS-Alex',
                interpretation='Shared LiDAR-supervised parent initialization; RGB-only vs RGB+LiDAR fine-tuning, retrospective same-scene evaluation',
                observation_pointcloud_enabled=False, decision_allow_pointcloud=False)


def depth_statistics(error):
    values = np.asarray(error, dtype=np.float64).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Empty/nonfinite geometric measurement')
    return dict(points=len(values), mae_m=float(np.abs(values).mean()),
                rmse_m=float(np.sqrt(np.mean(values**2))),
                median_abs_m=float(np.median(np.abs(values))),
                p95_abs_m=float(np.percentile(np.abs(values),95)), bias_m=float(values.mean()))
