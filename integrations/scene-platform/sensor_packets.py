"""Model-neutral simulated pointcloud boundary, with no model or controller imports.

PointCloudSource.capture is the live path; load_frame is the checked replay path.
Neither path invokes inference or changes the original camera packet.
"""
from dataclasses import dataclass
import math
import copy
import numpy as np
from sensor_contracts import configuration

SCHEMA = 'simulated_pointcloud_frame_v1'

@dataclass
class PointCloudFrame:
    data: dict
    metadata: dict

def _pose(value):
    # Reuse the mounting contract for rotation/finite/homogeneous checks; world
    # translation has no mounting-size limit.
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('Expected finite 4x4 pose')
    rotation = matrix[:3, :3]
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6, rtol=0) or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5, rtol=0) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5, rtol=0):
        raise ValueError('Invalid rigid pose')
    return matrix

def validate_frame(frame):
    m, d = frame.metadata, frame.data
    if m.get('schema') != SCHEMA or m.get('physical_lidar_certified') is not False:
        raise ValueError('Unsupported/ambiguous pointcloud provenance')
    if m.get('provider') not in ('gaussian_depth_scan_v1', 'camera_depth_pointcloud_v1'):
        raise ValueError('Unknown pointcloud provider')
    c=configuration(m['configuration'])
    if not c['enabled'] or any(m[key]!=c[key] for key in ('provider','scan_mode','scene_layers','forward_fov_deg')):raise ValueError('Pointcloud configuration/provenance mismatch')
    points = np.asarray(d['xyz_sensor'])
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype != np.float32 or not np.isfinite(points).all():
        raise ValueError('Expected finite float32 Nx3 xyz_sensor')
    _pose(d['sensor_to_ego']);_pose(d['sensor_to_world'])
    fps, timestamp, index = m['fps'], m['source_timestamp_s'], m['source_frame']
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid sensor fps')
    if type(index) is not int or index < 0 or type(timestamp) not in (int, float) or not math.isfinite(timestamp) or not np.isclose(timestamp*fps, index, atol=1e-6, rtol=0):
        raise ValueError('Pointcloud source clock mismatch')
    if np.asarray(d['source_frame']).item() != index or not np.isclose(float(np.asarray(d['source_timestamp_s']).item()), timestamp, atol=1e-8, rtol=0):
        raise ValueError('Pointcloud arrays/metadata clock mismatch')
    if not isinstance(m.get('generation'), str) or type(m.get('revision')) is not int:
        raise ValueError('Missing scene generation/revision')
    if m.get('frame_convention') != 'x-forward/y-left/z-up; metres':
        raise ValueError('Unsupported sensor axes/units')
    if m['provider']=='gaussian_depth_scan_v1':
        valid=np.asarray(d['valid']);ranges=np.asarray(d['range_m']);rays=np.asarray(d['beam_directions']);indices=np.asarray(d['ray_index'])
        if valid.ndim!=1 or valid.dtype!=np.bool_ or ranges.shape!=valid.shape or rays.shape!=(len(valid),3):
            raise ValueError('Invalid organized scan dimensions')
        if not np.isfinite(ranges).all() or not np.isfinite(rays).all() or not np.allclose(np.linalg.norm(rays,axis=1),1.,atol=1e-5):
            raise ValueError('Invalid scan ranges/directions')
        if not np.array_equal(indices,np.flatnonzero(valid)) or len(points)!=int(valid.sum()) or np.any(ranges[~valid]!=0) or np.any(ranges[valid]<=0):
            raise ValueError('Scan hit/index mismatch')
        if not np.allclose(points,rays[valid]*ranges[valid,None],atol=1e-4,rtol=1e-5):
            raise ValueError('Scan xyz/range mismatch')
    return frame

class PointCloudSource:
    """Capture each requested current observation. Recording cadence is separate.

    Consumers must call this on the live observation path to obtain live data.
    No ground-truth actor labels, boxes or future trajectories are returned.
    """
    def __init__(self, value=None):
        self.config = configuration(value)

    def capture(self, session, packet):
        c = self.config
        if not c['enabled']:
            return None
        from optional_sensors import rgbd_cloud, render_cube, sample_cube
        pose = _pose(packet['ego_to_world'])
        source = float(packet['timestamp_s'])
        fps=session.spec.fps;index=packet['source_frame']
        if type(fps) not in (int,float) or not math.isfinite(fps) or fps<=0 or type(index) is not int or index<0 or not math.isfinite(source) or not np.isclose(source*fps,index,atol=1e-6,rtol=0):raise ValueError('Pointcloud source clock mismatch')
        if c['provider'] == 'camera_depth_pointcloud_v1':
            data, audit, renders = rgbd_cloud(packet, c), [], 0
        else:
            views = render_cube(session.backend, pose, source, c)
            data, audit, renders = sample_cube(views, c), views[0]['layer_selection'], 6
        mount = np.asarray(c['sensor_to_ego'], dtype=float)
        data.update(sensor_to_ego=mount, sensor_to_world=pose@mount,
                    source_timestamp_s=np.asarray(source), source_frame=np.asarray(packet['source_frame']))
        metadata = dict(configuration=copy.deepcopy(c),schema=SCHEMA, provider=c['provider'], scan_mode=c['scan_mode'],
            forward_fov_deg=c['forward_fov_deg'], scene_layers=c['scene_layers'], fps=session.spec.fps,
            source_frame=int(packet['source_frame']), source_timestamp_s=source,
            generation=session.generation, revision=session.revision, scene_state_token=packet['model_cache_token'],
            frame_convention='x-forward/y-left/z-up; metres', physical_lidar_certified=False,
            coverage='camera_fov' if c['provider']=='camera_depth_pointcloud_v1' else ('forward_sector' if c['scan_mode']=='forward' else 'full_azimuth'),
            available_features=['x','y','z'], missing_features=['intensity','doppler','per_point_timestamp'],
            extra_gaussian_view_renders=renders, layer_selection=audit)
        return validate_frame(PointCloudFrame(data, metadata))

def to_model_input(frame, *, coordinates='ego', features=('x','y','z'), expected_source_frame=None,
                   expected_generation=None, expected_revision=None):
    """Explicit coordinate conversion; unsupported features fail rather than fill 0.

    Disabled source returns None. Empty observed clouds remain an empty Nx3
    array and are distinct from a disabled/missing sensor.
    """
    if frame is None:
        return None
    validate_frame(frame)
    if tuple(features) != ('x','y','z'):
        raise ValueError('Only xyz is available; intensity/velocity cannot be fabricated')
    m, d = frame.metadata, frame.data
    for key, expected in [('source_frame',expected_source_frame),('generation',expected_generation),('revision',expected_revision)]:
        if expected is not None and m[key] != expected:
            raise ValueError('Stale/mismatched sensor '+key)
    if coordinates not in ('sensor','ego','world'):
        raise ValueError('Unknown output coordinates')
    points = d['xyz_sensor'].copy()
    if coordinates != 'sensor':
        transform = d['sensor_to_ego'] if coordinates == 'ego' else d['sensor_to_world']
        points = (points@transform[:3,:3].T+transform[:3,3]).astype(np.float32)
    return dict(points=points, features=list(features), coordinates=coordinates,
                source_frame=m['source_frame'], source_timestamp_s=m['source_timestamp_s'],
                generation=m['generation'], revision=m['revision'], simulated=True,
                provider=m['provider'], coverage=m['coverage'],scene_layers=m['scene_layers'],
                calibration=dict(sensor_to_ego=d['sensor_to_ego'].copy(),sensor_to_world=d['sensor_to_world'].copy(),
                                 ego_to_world=d['sensor_to_world']@np.linalg.inv(d['sensor_to_ego'])))

def load_frame(receipt_path):
    """Read verified recorder output. Historical v1 receipts need explicit re-export."""
    from platform_io import read, verify
    r = read(receipt_path)
    if r.get('packet_schema') != SCHEMA:
        raise ValueError('Legacy receipt lacks the model-neutral contract; re-export explicitly')
    verify(r['points'])
    with np.load(r['points']['path'], allow_pickle=False) as z:
        data = {key:z[key].copy() for key in z.files}
    metadata = r['packet_metadata']
    for key in ('provider','source_frame','source_timestamp_s','generation','revision','fps','scene_layers','scan_mode','forward_fov_deg','physical_lidar_certified'):
        if metadata.get(key)!=r.get(key):raise ValueError('Recorded metadata mismatch: '+key)
    if metadata.get('schema')!=r['packet_schema']:raise ValueError('Recorded packet schema mismatch')
    for key in ('sensor_to_ego','sensor_to_world'):
        if not np.allclose(data[key],r[key],atol=1e-8,rtol=0):
            raise ValueError('Recorded calibration mismatch')
    return validate_frame(PointCloudFrame(data, metadata))
