"""Read real Waymo range images and nuScenes raw five-channel laser packets."""
import json
import os
from pathlib import Path
import struct
import sys
import zlib
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import spherical_grid,directions

ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT/'outputs/paper_part1_2_runs'
DATA=Path(os.environ.get('ACTORSIM_DATA_ROOT','/inspire/hdd/global_user/guoluosong-253108120129/adscenegraph/data'))

def transform(record):
    m=np.eye(4);q=record['rotation'];m[:3,:3]=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix();m[:3,3]=record['translation'];return m

def records(path):
    # TFRecord framing; protobuf payload is independent of TensorFlow runtime.
    with Path(path).open('rb') as handle:
        while True:
            header=handle.read(12)
            if not header:return
            if len(header)!=12:raise ValueError('Truncated TFRecord header')
            length=struct.unpack('<Q',header[:8])[0];payload=handle.read(length);crc=handle.read(4)
            if len(payload)!=length or len(crc)!=4:raise ValueError('Truncated TFRecord payload')
            yield payload

def waymo(protocol):
    sys.path.insert(0,str(RUNS/'proto_deps'))
    from waymo_open_dataset import dataset_pb2 as pb
    scene=int(protocol['scene']);name=(DATA/'waymo_train_list.txt').read_text().splitlines()[scene].strip()
    path=DATA/'waymo/raw'/(name+'.tfrecord')
    if not path.is_file():raise FileNotFoundError(f'Missing native Waymo TFRecord: {path}')
    for i,payload in enumerate(records(path)):
        if i<protocol['start_timestep']:continue
        if i>protocol['end_timestep_inclusive']:break
        f=pb.Frame();f.ParseFromString(payload)
        expected=np.loadtxt(Path(protocol['source_data'])/'ego_pose'/f'{i:03d}.txt')
        ego=np.asarray(f.pose.transform).reshape(4,4)
        if not np.allclose(expected,ego,atol=1e-7,rtol=0):raise ValueError(f'Waymo raw/processed frame mismatch: {i}')
        cal=next(c for c in f.context.laser_calibrations if c.name==pb.LaserName.TOP)
        lidar=next(c for c in f.lasers if c.name==pb.LaserName.TOP)
        mat=pb.MatrixFloat();mat.ParseFromString(zlib.decompress(lidar.ri_return1.range_image_compressed))
        raw=np.asarray(mat.data,np.float32).reshape(mat.shape.dims);h,w=raw.shape[:2]
        if not len(cal.beam_inclinations):raise ValueError('Explicit TOP beam inclinations missing')
        beams=np.asarray(cal.beam_inclinations);extr=np.asarray(cal.extrinsic.transform).reshape(4,4)
        if len(beams)!=h or np.any(np.diff(beams)<=0):
            raise ValueError('TOP calibration is not ascending in native row convention; refusing a silent row permutation')
        # Official Waymo azimuth: (W-u-.5)/W*2pi - pi - extrinsic_yaw.
        # Keep the raw pixel centers, not an approximate rounded column shift.
        correction=np.arctan2(extr[1,0],extr[0,0])
        offset=-np.pi/w-correction
        rotation=np.eye(4);rotation[:3,:3]=Rotation.from_euler('z',offset).as_matrix()
        pose=ego@extr@rotation
        # Native rows are top-to-bottom, calibrated beams ascending in CUDA.
        beams=np.sort(beams);ranges=np.maximum(raw[...,0],0);hit=raw[...,0]>0
        intensity=np.where(hit,raw[...,1],0)
        yield i,dict(range=ranges,intensity=intensity,hit=hit,valid_ray=np.ones_like(hit),
            beam_inclinations=beams,lidar_to_world=pose,lidar_to_ego=extr@rotation,ego_to_world=ego,
            physical_lidar_to_ego=extr,canonical_rayframe_to_physical_lidar=rotation,
            timestamp_us=np.int64(f.timestamp_micros),hfov=np.float64(2*np.pi),
            sensor_family='Waymo TOP',source=str(path),ray_hit_observed=True,
            motion_model='raw rolling sweep; frame reference pose; no synthetic motion compensation',
            azimuth_offset_rad=offset,beam_calibration='native laser calibration')

def nuscenes(protocol):
    root=Path(os.environ.get('NUSCENES_RAW_ROOT',str(DATA/'sets/nuscenes')))
    version='v1.0-mini' if '/mini/' in protocol['source_data'] else 'v1.0-trainval'
    def read(name):return json.loads((root/version/(name+'.json')).read_text())
    scenes=read('scene');scene=scenes[int(protocol['scene'].split('-')[-1])]
    samples={r['token']:r for r in read('sample')};sds={r['token']:r for r in read('sample_data')}
    calibrations={r['token']:r for r in read('calibrated_sensor')};poses={r['token']:r for r in read('ego_pose')}
    sensors={r['token']:r for r in read('sensor')}
    lidar_cal={k for k,v in calibrations.items() if sensors[v['sensor_token']]['channel']=='LIDAR_TOP'}
    key=[];token=scene['first_sample_token']
    while token:
        r=samples[token];key.append(r);token=r['next']
    timestamps=[]
    for left,right in zip(key[:-1],key[1:]):timestamps.extend([int(left['timestamp']+(right['timestamp']-left['timestamp'])*j/5) for j in range(5)])
    timestamps.append(key[-1]['timestamp'])
    if len(timestamps)!=protocol['end_timestep_inclusive']+1:raise ValueError('nuScenes interpolation length differs from locked processed data')
    first=next(r for r in sds.values() if r['sample_token']==key[0]['token'] and r['calibrated_sensor_token'] in lidar_cal and r['is_key_frame'])
    sweeps=[];r=first
    while True:
        sweeps.append(r)
        if not r['next']:break
        r=sds[r['next']]
    times=np.asarray([r['timestamp'] for r in sweeps]);beam_samples={i:[] for i in range(32)}
    # Estimate ring directions only from TRAIN returns, not test observations.
    for frame in protocol['train_frames'][::max(1,len(protocol['train_frames'])//12)]:
        record=sweeps[int(np.argmin(abs(times-timestamps[frame])))];raw=np.fromfile(root/record['filename'],np.float32).reshape(-1,5)
        alpha=np.arctan2(raw[:,2],np.linalg.norm(raw[:,:2],axis=1))
        for ring in range(32):beam_samples[ring].append(alpha[raw[:,4]==ring])
    ring_angles=np.array([np.median(np.concatenate(beam_samples[r])) for r in range(32)])
    if not np.isfinite(ring_angles).all():raise ValueError('Missing raw nuScenes ring measurements')
    beams=np.sort(ring_angles)
    for i,t in enumerate(timestamps):
        if i<protocol['start_timestep']:continue
        record=sweeps[int(np.argmin(abs(times-t)))];path=root/record['filename']
        raw=np.fromfile(path,np.float32).reshape(-1,5)
        processed=np.fromfile(Path(protocol['source_data'])/'lidar'/f'{i:03d}.bin',np.float32).reshape(-1,4)
        if processed.shape!=raw[:,:4].shape or not np.array_equal(processed,raw[:,:4]):raise ValueError(f'nuScenes raw/processed point mismatch at {i}')
        l2e=transform(calibrations[record['calibrated_sensor_token']]);e2w=transform(poses[record['ego_pose_token']]);l2w=e2w@l2e
        expected=np.loadtxt(Path(protocol['source_data'])/'lidar_pose'/f'{i:03d}.txt')
        if not np.allclose(l2w,expected,atol=1e-7,rtol=0):raise ValueError('nuScenes LiDAR pose mismatch')
        # nuScenes does not publish fired no-return packets in these .bin files.
        # Empty bins are UNKNOWN, never supervised/evaluated as real ray drops.
        ranges,intensity,hit=spherical_grid(raw[:,:3],raw[:,3]/255.,beams,2048)
        yield i,dict(range=ranges,intensity=intensity,hit=hit,valid_ray=hit.copy(),
            beam_inclinations=beams,lidar_to_world=l2w,lidar_to_ego=l2e,ego_to_world=e2w,
            physical_lidar_to_ego=l2e,canonical_rayframe_to_physical_lidar=np.eye(4),
            timestamp_us=np.int64(record['timestamp']),target_timestamp_us=np.int64(t),hfov=np.float64(2*np.pi),
            sensor_family='nuScenes LIDAR_TOP',source=str(path),ray_hit_observed=False,
            beam_calibration='TRAIN-only median elevation by raw ring; not factory beam table',
            ray_grid='2048-column canonical resampling of measured returns; empty bins unknown',
            raw_xyz=raw[:,:3],raw_intensity=raw[:,3]/255.,raw_ring=raw[:,4],
            raw_scene_name=scene['name'],sample_data_token=record['token'])

def stream(protocol):return waymo(protocol) if protocol['dataset']=='Waymo' else nuscenes(protocol)
