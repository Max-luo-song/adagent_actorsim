"""Six virtual cameras; this is not a measured six-camera dataset calibration."""
import copy
import math
from sensor_contracts import DEFAULT as LIDAR_DEFAULT, configuration as lidar_configuration

NAMES = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT', 'CAM_FRONT_RIGHT']
YAWS = [0, 60, 120, 180, -120, -60]
DEFAULT = dict(enabled=False, provider='virtual_surround_rgb_v1', record_every_n_steps=1,
               width=640, height=360, horizontal_fov_deg=90., scene_layers='all',
               sensor_to_ego=copy.deepcopy(LIDAR_DEFAULT['sensor_to_ego']))
SCHEMA = dict(type='object', additionalProperties=False, properties={
    'enabled': dict(type='boolean'), 'provider': dict(enum=['virtual_surround_rgb_v1']),
    'record_every_n_steps': dict(type='integer', minimum=1, maximum=188),
    'width': dict(type='integer', minimum=64, maximum=1920),
    'height': dict(type='integer', minimum=32, maximum=1080),
    'horizontal_fov_deg': dict(type='number', minimum=60, maximum=140),
    'scene_layers': dict(enum=['all', 'background_only']),
    'sensor_to_ego': dict(type='array', minItems=4, maxItems=4, items=dict(type='array', minItems=4, maxItems=4, items=dict(type='number')))})

def configuration(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value)-set(DEFAULT):
        raise ValueError('Unknown surround configuration field')
    c = copy.deepcopy(DEFAULT)
    c.update(copy.deepcopy(value))
    lidar_configuration({key: c[key] for key in ('enabled', 'record_every_n_steps', 'sensor_to_ego', 'scene_layers')})
    if c['provider'] != DEFAULT['provider']:
        raise ValueError('Unknown surround provider')
    for key, lo, hi in [('width', 64, 1920), ('height', 32, 1080)]:
        if type(c[key]) is not int or not lo <= c[key] <= hi:
            raise ValueError('Invalid surround '+key)
    fov = c['horizontal_fov_deg']
    if type(fov) not in (int, float) or not math.isfinite(fov) or not 60 <= fov <= 140:
        raise ValueError('Surround FOV must cover six yaw directions spaced 60 degrees apart')
    return c
