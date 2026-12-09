"""Virtual surround RGB recorder sharing the live backend, pose and actor clock."""
import types
import time
import numpy as np
from platform_io import Path, asset, write, read, verify
from surround_contracts import configuration, NAMES, YAWS
from optional_sensors import face_rotation
from sensor_layers import select_layers

SLOTS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']

def render_views(backend, pose, timestamp, c):
    original, last = backend.cameras_data, backend._last
    if set(original) != {0, 1, 2}:
        raise ValueError('Expected registered three-camera backend')
    template = original[0]
    w, h = c['width'], c['height']
    f = w/(2*np.tan(np.deg2rad(c['horizontal_fov_deg'])/2))
    k = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]], np.float32)
    mount = np.asarray(c['sensor_to_ego'])
    views = []
    try:
        with select_layers(backend, c['scene_layers']) as audit:
            for start in (0, 3):
                cameras = {}
                for slot in range(3):
                    angle = np.deg2rad(YAWS[start+slot])
                    local = np.eye(4)
                    local[:3, :3] = face_rotation([np.cos(angle), np.sin(angle), 0])
                    cameras[slot] = types.SimpleNamespace(
                        cam_to_ego=mount@local, is_fisheye=False,
                        intrinsics=backend.torch.as_tensor(k, device=template.intrinsics.device)[None].repeat(backend.frames, 1, 1),
                        distortions=template.distortions, unique_img_idx=template.unique_img_idx,
                        HEIGHT=h, WIDTH=w, egocar_mask=None, ego_template=None)
                backend.cameras_data = cameras
                raw = backend.render(pose, timestamp)
                for slot, name in enumerate(SLOTS):
                    view = dict(raw['cameras'][name])
                    if np.asarray(view['rgb']).shape != (h, w, 3):
                        raise ValueError('Virtual camera RGB shape mismatch')
                    # Verify the backend applied the requested mount, rather than
                    # silently reusing its original calibrated camera pose.
                    expected = np.asarray(pose)@cameras[slot].cam_to_ego
                    if not np.allclose(view['camera_to_world'], expected, atol=1e-4):
                        raise ValueError('Virtual camera pose mismatch')
                    if not np.allclose(view['K'], k, atol=1e-4):
                        raise ValueError('Virtual camera intrinsics mismatch')
                    view.update(name=NAMES[start+slot], yaw_deg=YAWS[start+slot])
                    views.append(view)
        if c['scene_layers']=='background_only' and not audit:
            raise RuntimeError('Background selection was not executed')
        return views, audit
    finally:
        backend.cameras_data, backend._last = original, last

class Recorder:
    def __init__(self, value, out, event=lambda *args: None):
        self.config, self.out, self.frames, self.event = configuration(value), Path(out), [], event

    def record(self, session, packet):
        c = self.config
        if not c['enabled']:
            return None
        if not hasattr(self, 'start_frame'):
            self.start_frame = packet['source_frame']
        index = int(packet['source_frame'])-self.start_frame
        if index % c['record_every_n_steps']:
            return None
        if not np.isclose(packet['timestamp_s']*session.spec.fps, packet['source_frame'], atol=1e-6):
            raise ValueError('Surround source clock mismatch')
        folder = self.out/f'{index:04d}'
        folder.mkdir(parents=True, exist_ok=False)
        began = time.monotonic()
        views, audit = render_views(session.backend, packet['ego_to_world'], packet['timestamp_s'], c)
        from PIL import Image, ImageDraw
        images = []
        canvas = Image.new('RGB', (3*c['width'], 2*(c['height']+28)), '#181818')
        pen = ImageDraw.Draw(canvas)
        for i, view in enumerate(views):
            im = Image.fromarray(view['rgb'])
            path = folder/(view['name']+'.png')
            im.save(path)
            images.append(asset(path))
            x, y = (i % 3)*c['width'], (i//3)*(c['height']+28)
            canvas.paste(im, (x, y+28))
            pen.text((x+4, y+6), f'{view["name"]} yaw={view["yaw_deg"]} | virtual', fill='white')
        grid = folder/'surround_grid.png'
        canvas.save(grid)
        calibration = folder/'calibration.npz'
        np.savez_compressed(calibration, K=np.stack([v['K'] for v in views]),
            camera_to_world=np.stack([v['camera_to_world'] for v in views]),
            sensor_to_ego=np.asarray(c['sensor_to_ego']), ego_to_world=np.asarray(packet['ego_to_world']),
            yaw_deg=np.asarray(YAWS), camera_names=np.asarray(NAMES),
            source_frame=np.asarray(packet['source_frame']), source_timestamp_s=np.asarray(packet['timestamp_s']))
        record = dict(schema='virtual_surround_frame_v1', provider=c['provider'], source_frame=packet['source_frame'],
            source_timestamp_s=packet['timestamp_s'], generation=session.generation, revision=session.revision,
            scene_state_token=packet['model_cache_token'], virtual_calibration=True, measured_calibration=False,
            appearance_anchor_source_camera_id=0, scene_layers=c['scene_layers'], layer_selection=audit,
            camera_order=NAMES, images=images, grid=asset(grid), calibration=asset(calibration),
            extra_gaussian_view_renders=6, feeds_UniAD=False, feeds_controller=False,
            wall_seconds=time.monotonic()-began)
        write(folder/'receipt.json', record)
        self.frames.append(asset(folder/'receipt.json'))
        self.flush()
        return record

    def flush(self):
        if self.config['enabled']:
            write(self.out/'manifest.json', dict(schema='virtual_surround_sequence_v1', config=self.config,
                frames=self.frames, frame_count=len(self.frames), feeds_UniAD=False, feeds_controller=False))

def summarize(task, work, report):
    c = configuration(task.get('sensors', {}).get('surround_rgb'))
    result = dict(enabled=c['enabled'], frame_count=0, checks_passed=True, artifacts=[], feeds_UniAD=False, feeds_controller=False)
    if not c['enabled']:
        return result
    path = Path(work)/'surround_rgb/manifest.json'
    if not path.exists():
        return dict(result, checks_passed=False, error='Enabled surround recorder has no manifest')
    manifest = read(path)
    rows, artifacts = [], [dict(kind='surround_manifest', **asset(path))]
    for receipt in manifest['frames']:
        verify(receipt)
        row = read(receipt['path'])
        rows.append(row)
        for member in [receipt, row['grid'], row['calibration']]+row['images']:
            verify(member)
            artifacts.append(dict(kind='surround_member', **member))
    start = report['initial_context']['source_frame']
    expected = [o['index']+start for o in report['observations'] if o['index'] % c['record_every_n_steps']==0]
    checks = dict(configuration_matches=manifest['config']==c,
        frame_clock=[r['source_frame'] for r in rows]==expected,
        source_clock=all(np.isclose(r['source_timestamp_s'], r['source_frame']*.1) for r in rows),
        camera_order=all(r['camera_order']==NAMES and len(r['images'])==6 for r in rows),
        edited_revision=all(r['revision']==(1 if task['edits'] else 0) for r in rows),
        same_generation=len({r['generation'] for r in rows})==1,
        scene_layers=all(r['scene_layers']==c['scene_layers'] and (c['scene_layers']=='all' or bool(r['layer_selection'])) for r in rows),
        no_online_consumer=all(r['feeds_UniAD'] is False and r['feeds_controller'] is False for r in rows))
    return dict(result, frame_count=len(rows), checks=checks, checks_passed=bool(rows) and all(checks.values()), artifacts=artifacts)
