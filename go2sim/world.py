from __future__ import annotations

from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from .layouts import load_scene

ROOT = Path(__file__).resolve().parents[1]
SCENES = {'perimeter': '周界巡逻', 'building_corridor': '楼宇走廊', 'building_rooms': '多房间探测',
          'corridor': '走廊巡检（旧示例）', 'warehouse': '仓储配送（旧示例）', 'hall': '大厅通行（旧示例）'}

def settings(path=None):
    with open(path or ROOT / 'configs/sensors.yaml') as f:
        return yaml.safe_load(f)

def number(values):
    return ' '.join(f'{v:.8g}' for v in values)

def rotation(rpy):
    return Rotation.from_euler('xyz', rpy, degrees=True).as_matrix()

def quat_wxyz(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return number([w, x, y, z])

def geom(parent, name, kind, pos, size, color, **kw):
    return ET.SubElement(parent, 'geom', name=name, type=kind, pos=number(pos), size=number(size), rgba=number(color), **kw)

def actor_specs():
    # All actors move continuously on closed ellipses; phase controls initial spacing.
    return [
        dict(name='person_1', kind='person', center=[-2.5, -.5], radius=[.7, .4], period=23., phase=math.pi),
        dict(name='person_2', kind='person', center=[0.8, 1.0], radius=[1.5, .5], period=29., phase=0.5),
        dict(name='person_3', kind='person', center=[5.2, .2], radius=[1.2, .6], period=25., phase=0.1),
        dict(name='cart_1', kind='cart', center=[-1.5, -1.0], radius=[1.5, .35], period=31., phase=0.7),
        dict(name='cart_2', kind='cart', center=[3.6, -1.1], radius=[1.5, .35], period=37., phase=1.1),
    ]

def actor_pose(spec, t):
    if 'waypoints_m' in spec:
        points = np.asarray(spec['waypoints_m'], float)
        delta = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(delta, axis=1)
        distance = (t * spec['speed_mps'] + spec.get('phase', 0)) % lengths.sum()
        index = min(int(np.searchsorted(np.cumsum(lengths), distance, side='right')), len(points)-1)
        offset = distance - lengths[:index].sum()
        xy = points[index] + delta[index] * offset / lengths[index]
        return np.r_[xy, 0.], math.atan2(delta[index, 1], delta[index, 0])
    phase = spec['phase'] + 2 * math.pi * t / spec['period']
    rx, ry = spec['radius']; cx, cy = spec['center']
    return np.array([cx + rx * math.cos(phase), cy + ry * math.sin(phase), 0.0]), math.atan2(ry * math.cos(phase), -rx * math.sin(phase))

def build_world(scene, cfg, layout=None):
    if scene not in SCENES:
        raise ValueError(f'Unknown scene: {scene}')
    layout = layout if layout is not None else load_scene(scene)
    root = ET.parse(ROOT / 'assets/unitree_go2/go2.xml').getroot()
    root.find('compiler').set('meshdir', str(ROOT / 'assets/unitree_go2/assets'))
    root.find('option').set('timestep', str(cfg['simulation']['timestep']))
    root.find('option').set('iterations', '30')
    # External PD policy supplies damping. Avoid adding the Menagerie default damping twice.
    default_joint = root.find("default/default[@class='go2']/joint")
    default_joint.set('damping', '0.0'); default_joint.set('frictionloss', '0.0')
    key = root.find('keyframe')
    if key is not None:
        root.remove(key)
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='960', offheight='600', azimuth='135', elevation='-30')
    ET.SubElement(visual, 'quality', shadowsize='2048', offsamples='2')
    ET.SubElement(visual, 'map', znear='0.01', zfar='80')
    asset = root.find('asset')
    ET.SubElement(asset, 'texture', name='floor_tex', type='2d', builtin='checker', rgb1='.20 .26 .30', rgb2='.24 .30 .34', width='512', height='512')
    ET.SubElement(asset, 'material', name='floor_mat', texture='floor_tex', texrepeat='20 12', texuniform='true', reflectance='0')
    ET.SubElement(asset, 'texture', name='sky', type='skybox', builtin='gradient', rgb1='.17 .18 .20', rgb2='.027 .028 .031', width='256', height='1536')
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='0 0 10', dir='0 0 -1', ambient='.4 .4 .4', diffuse='.8 .8 .8', castshadow='true')
    ET.SubElement(world, 'light', pos='-6 -4 6', dir='.3 .3 -1', diffuse='.45 .45 .45', castshadow='false')
    for obj in layout['geometries']:
        kwargs = {}
        if obj.get('material'):
            kwargs['material'] = obj['material']
        if obj.get('rpy_deg'):
            kwargs['quat'] = quat_wxyz(rotation(obj['rpy_deg']))
        geom(world, obj['name'], obj['kind'], obj['position_m'], obj['size_m'], obj['rgba'], **kwargs)
    base = world.find("body[@name='base']")
    cam = cfg['camera']; lid = cfg['lidar']
    # MuJoCo camera local axes: +X right, +Y up, -Z forward.
    cam_R = rotation(cam['rpy_deg']) @ np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    ET.SubElement(base, 'camera', name='d435i', pos=number(cam['position']), quat=quat_wxyz(cam_R), fovy=str(cam['vertical_fov_deg']))
    geom(base, 'd435i_case', 'box', cam['position'], [.025, .045, .015], [.13, .14, .16, 1], contype='0', conaffinity='0', group='2', mass='0')
    geom(base, 'lidar_case', 'cylinder', lid['position'], [.04, .035], [.2, .22, .23, 1], contype='0', conaffinity='0', group='2', mass='0')
    for spec in layout['actors']:
        body = ET.SubElement(world, 'body', name=spec['name'], mocap='true', pos='0 0 0')
        # Actors have collision geometry but follow prescribed trajectories (kinematic obstacles).
        if spec['kind'] == 'person':
            blue = [.04, .38, .94, 1]
            geom(body, spec['name']+'_torso', 'capsule', [0, 0, 1.12], [.19, .24], blue)
            geom(body, spec['name']+'_head', 'sphere', [0, 0, 1.65], [.14], [.74, .60, .48, 1])
            for side in [-1, 1]:
                geom(body, spec['name']+f'_leg{side}', 'capsule', [0, side*.12, .40], [.075, .30], [.12, .12, .14, 1])
                geom(body, spec['name']+f'_arm{side}', 'capsule', [0, side*.23, 1.06], [.07, .24], blue)
        else:
            geom(body, spec['name']+'_load', 'box', [0, 0, .58], [.38, .27, .3], [1, .25, .025, 1])
            geom(body, spec['name']+'_deck', 'box', [0, 0, .22], [.46, .33, .05], [.18, .2, .23, 1])
            for x in [-.30, .30]:
                for y in [-.26, .26]:
                    geom(body, spec['name']+f'_wheel{x}_{y}', 'cylinder', [x, y, .12], [.10, .04], [.06, .07, .08, 1], quat='.70710678 .70710678 0 0')
    return ET.tostring(root, encoding='unicode')
