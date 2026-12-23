"""Measured scene layouts, per-environment scenario profiles, and movable obstacle schemas."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENES = ROOT / 'configs/scenes'
SIZES = {'plane': 3, 'box': 3, 'sphere': 1, 'capsule': 2, 'cylinder': 2, 'ellipsoid': 3}


def vector(value, length, label, positive=False):
    a = np.asarray(value, dtype=float)
    if a.shape != (length,) or not np.isfinite(a).all() or (positive and np.any(a <= 0)):
        raise ValueError(f'{label}: expected {length} finite {"positive " if positive else ""}numbers')
    return a


def waypoints(value, label):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError(f'{label}: expected at least two finite XY waypoints in metres')
    if np.any(np.linalg.norm(np.roll(a, -1, axis=0) - a, axis=1) < .01):
        raise ValueError(f'{label}: consecutive/closing waypoints must be distinct')
    return a


def resolve_scene_path(scene, directory=None, environment=None):
    if directory is not None:
        return Path(directory) / f'{scene}.json'
    env_id = environment['id'] if isinstance(environment, dict) else environment
    if env_id:
        candidate = DEFAULT_SCENES / env_id / f'{scene}.json'
        if candidate.is_file():
            return candidate
    return DEFAULT_SCENES / f'{scene}.json'


def load_scene(scene, directory=None, environment=None):
    if not re.fullmatch(r'[a-z][a-z0-9_]*', scene):
        raise ValueError('Invalid scene identifier')
    path = resolve_scene_path(scene, directory, environment)
    raw = path.read_bytes()
    layout = json.loads(raw)
    if layout.get('schema_version') != 1 or layout.get('id') != scene:
        raise ValueError(f'{path}: scene id or schema_version mismatch')
    if not isinstance(layout.get('name'), str) or not layout['name'].strip():
        raise ValueError('Scene name is required')
    bounds = vector(layout['bounds_m'], 4, 'bounds_m')
    if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
        raise ValueError('bounds_m must be xmin, xmax, ymin, ymax')

    def inside(points, label):
        if np.any((points[:, 0] < bounds[0]) | (points[:, 0] > bounds[1]) |
                  (points[:, 1] < bounds[2]) | (points[:, 1] > bounds[3])):
            raise ValueError(f'{label}: path is outside map bounds')

    inside(waypoints(layout['robot_route_m'], 'robot_route_m'), 'robot_route_m')
    names = set()
    for obj in layout['geometries']:
        name = obj['name']
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('Geometry names must be unique and nonempty')
        names.add(name)
        vector(obj['position_m'], 3, name)
        color = vector(obj['rgba'], 4, name + '.rgba')
        if np.any((color < 0) | (color > 1)):
            raise ValueError('RGBA values must be between zero and one')
        if obj.get('role') not in ('structure', 'fixed_obstacle'):
            raise ValueError('Geometry role must be structure or fixed_obstacle')
        if obj['kind'] not in SIZES:
            raise ValueError(f'Unsupported geometry {obj["kind"]}; use measured primitive geometry')
        vector(obj['size_m'], SIZES[obj['kind']], name + '.size_m', positive=True)
        if 'rpy_deg' in obj:
            vector(obj['rpy_deg'], 3, name + '.rpy_deg')
        if obj.get('material') not in (None, 'floor_mat'):
            raise ValueError('Unsupported geometry material')
    if not layout['geometries']:
        raise ValueError('A scene requires static geometry')
    actors = layout['actors']
    if len(actors) < 5 or {a['kind'] for a in actors} != {'person', 'cart'}:
        raise ValueError('A validation scene requires at least five moving actors, including people and carts')
    actor_names = set()
    for actor in actors:
        if not isinstance(actor['name'], str) or not actor['name'] or actor['name'] in actor_names:
            raise ValueError('Actor names must be unique and nonempty')
        actor_names.add(actor['name'])
        if 'waypoints_m' in actor:
            points = waypoints(actor['waypoints_m'], actor['name'])
            inside(points, actor['name'])
            vector([actor['speed_mps']], 1, actor['name'] + '.speed_mps', positive=True)
        else:
            center = vector(actor['center'], 2, actor['name'] + '.center')
            radius = vector(actor['radius'], 2, actor['name'] + '.radius', positive=True)
            inside(np.array([center - radius, center + radius]), actor['name'])
            vector([actor['period']], 1, actor['name'] + '.period', positive=True)
        vector([actor.get('phase', 0)], 1, actor['name'] + '.phase')
    movable_names = set()
    for obs in layout.get('movable_obstacles', []):
        name = obs.get('name')
        if not isinstance(name, str) or not name or name in movable_names or name in actor_names or name in names:
            raise ValueError('Movable obstacle names must be unique and nonempty')
        movable_names.add(name)
        vector(obs['size_m'], 3, name + '.size_m', positive=True)
        if 'rgba' in obs:
            color = vector(obs['rgba'], 4, name + '.rgba')
            if np.any((color < 0) | (color > 1)):
                raise ValueError('Movable obstacle RGBA values must be between zero and one')
        states = obs.get('states', [])
        if len(states) < 2:
            raise ValueError(f'{name}: movable obstacle requires at least two scheduled states')
        prev_start = -1.0
        for idx, st in enumerate(states):
            start_s = float(st['start_s'])
            if start_s < prev_start:
                raise ValueError(f'{name}.states[{idx}]: start_s must be non-decreasing')
            prev_start = start_s
            pos = vector(st['position_m'], 3, f'{name}.states[{idx}].position_m')
            inside(np.array([pos[:2]]), f'{name}.states[{idx}]')
            if 'yaw_deg' in st:
                vector([st['yaw_deg']], 1, f'{name}.states[{idx}].yaw_deg')
    provenance = layout['provenance']
    if provenance.get('status') not in ('example', 'measured'):
        raise ValueError('provenance.status must be example or measured')
    evidence = provenance.get('evidence', [])
    if not isinstance(evidence, list) or not all(isinstance(e, str) for e in evidence):
        raise ValueError('provenance.evidence must list local source documents/photos')
    if provenance['status'] == 'measured':
        if not provenance.get('site') or not evidence:
            raise ValueError('Measured layouts require a real site name and evidence files')
        for name in evidence:
            if not (path.parent / name).is_file():
                raise ValueError(f'Missing scene measurement evidence: {name}')
    layout['source_file'] = str(path.resolve())
    layout['sha256'] = hashlib.sha256(raw).hexdigest()
    from .separation import validate_separation
    layout['separation_check'] = validate_separation(layout)
    return layout


def scene_summary(layout):
    return dict(
        id=layout['id'],
        name=layout['name'],
        profile_title=layout.get('scenario_profile', {}).get('title', layout['name']),
        profile_focus=layout.get('scenario_profile', {}).get('focus', ''),
        environment_variant=layout.get('scenario_profile', {}).get('environment', 'shared'),
        bounds_m=layout['bounds_m'],
        provenance=layout['provenance'],
        sha256=layout['sha256'],
        source_file=layout['source_file'],
        actor_counts={kind: sum(a['kind'] == kind for a in layout['actors']) for kind in ('person', 'cart')},
        movable_obstacle_count=len(layout.get('movable_obstacles', [])),
    )
