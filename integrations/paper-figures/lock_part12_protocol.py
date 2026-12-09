#!/usr/bin/env python3
"""Read archived configs/data and materialize exact, ordered test-frame manifests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'paper_assets_export/part1_2_reconstruction'
OUT = ROOT / 'outputs/paper_part1_2_runs/protocols'
AD = Path(os.environ.get('ACTORSIM_DATA_ROOT', '/inspire/hdd/global_user/guoluosong-253108120129/adscenegraph/data'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def resolve_data(data):
    raw = Path(data['data_root'])
    suffix = str(raw).split('/data/', 1)[-1]
    roots = [raw, AD / suffix]
    scene = f"{int(data['scene_idx']):03d}"
    return next((r / scene for r in roots if (r / scene / 'images').is_dir()), roots[-1] / scene)

def build(record):
    config = Path(record['config'])
    cfg = yaml.safe_load(config.read_text())
    data = cfg['data']; pixel = data['pixel_source']; source = resolve_data(data)
    cameras = pixel['cameras']; start = data['start_timestep']; end = data['end_timestep']
    ids = sorted({int(p.stem.split('_')[0]) for p in (source/'images').glob('*.jpg')})
    if not ids:
        raise FileNotFoundError(f'No native images: {source}/images')
    # Native DrivingDataset turns an inclusive end_timestep into an exclusive bound.
    pose_dir = source / ('lidar_pose' if (source/'lidar_pose').is_dir() else 'ego_pose')
    total_frames = len(list(pose_dir.iterdir()))
    last = total_frames-1 if end == -1 else end
    frames = list(range(start, last+1)); stride = pixel['test_image_stride']
    tests = [f for i, f in enumerate(frames) if i >= stride and i % stride == 0] if stride else []
    train = [f for f in frames if f not in set(tests)]
    samples=[]; missing=[]; sizes={}
    down = pixel['downscale_when_loading']
    for ci, cam in enumerate(cameras):
        p=source/'images'/f'{start:03d}_{cam}.jpg'
        with Image.open(p) as im: width,height=im.size
        scale=down[ci] if isinstance(down,list) else down
        sizes[str(cam)]={'raw_wh':[width,height], 'loaded_wh':[int(width/scale),int(height/scale)], 'downscale':scale}
    for frame in tests:
        for cam in cameras:
            p=source/'images'/f'{frame:03d}_{cam}.jpg'
            if not p.is_file(): missing.append(str(p))
            samples.append({'source_frame':frame,'relative_timestep':frame-start,'camera_id':cam,'gt_path':str(p),
                            'width':sizes[str(cam)]['loaded_wh'][0], 'height':sizes[str(cam)]['loaded_wh'][1]})
    metric_files=[Path(p) for p in record['metrics_files']]
    native = AD.parent/'Omniscenegraph'
    ego_dir = source/'ego_masks'
    if not ego_dir.is_dir(): ego_dir=native/'data/ego_masks'/data['dataset']
    ego_assets=[{'camera_id':cam,'path':str(ego_dir/f'{cam}.png'),
                 'sha256':sha(ego_dir/f'{cam}.png') if (ego_dir/f'{cam}.png').is_file() else None,
                 'missing_fallback':'all-zero mask'} for cam in cameras]
    checkpoint=Path(record['checkpoint']); st=checkpoint.stat()
    return dict(schema='paper_part12_locked_protocol_v1',dataset=record['dataset'],scene=record['scene'],
        source_data=str(source),config=str(config),config_sha256=sha(config),
        archived_checkpoint={'path':str(checkpoint),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'read_only_use':True},
        metric_sources=[{'path':str(p),'sha256':sha(p),'values':json.loads(p.read_text())} for p in metric_files],
        start_timestep=start,end_timestep_inclusive=last,cameras=cameras,resolutions=sizes,
        train_frames=train,test_frames=tests,test_samples=samples,missing_test_images=missing,
        pixel_source=pixel,lidar_source=data.get('lidar_source'),ego_mask_assets=ego_assets,
        archived_metric_protocol={'psnr':'native compute_psnr, full image including sky',
          'ssim':'skimage structural_similarity(data_range=1,channel_axis=-1); default uniform 7x7',
          'lpips':'TorchMetrics LPIPS AlexNet, normalize=True; RGB [0,1]',
          'aggregation':'native non_zero_mean; retain archived metrics separately from common uint8 reevaluation',
          'sky':'included in primary full-image score; occupied-region scores separate',
          'ego':'primary full-image score unmodified; noego/with_ego are separate variants',
          'resize':'PIL BILINEAR before optional cv2 undistort',
          'undistort':pixel.get('undistort',False)},
        comparison_constraints={'same_test_samples':True,'no_gt_copy_into_prediction':True,
          'no_archived_checkpoint_write':True,'no_smpl_deform_pbr_difix_in_hugsim':True,
          'online_pointcloud_to_controller':False})

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--scene',action='append'); args=parser.parse_args()
    records=json.loads((ASSETS/'canonical_image_runs.json').read_text()); OUT.mkdir(parents=True,exist_ok=True)
    index=[]
    for record in records:
        if args.scene and record['scene'] not in args.scene: continue
        protocol=build(record); path=OUT/f"{record['dataset']}_{record['scene']}.json"
        path.write_text(json.dumps(protocol,indent=2)+'\n')
        index.append(dict(dataset=record['dataset'],scene=record['scene'],protocol=str(path),sha256=sha(path),
                          train_frames=len(protocol['train_frames']),test_frames=len(protocol['test_frames']),
                          test_views=len(protocol['test_samples']),missing=len(protocol['missing_test_images']),
                          source_data=protocol['source_data']))
    (OUT/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print(json.dumps(index,indent=2))

if __name__=='__main__': main()
