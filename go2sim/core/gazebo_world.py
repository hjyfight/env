"""Generate native Gazebo SDF and a Go2 URDF from the existing robot asset."""
from pathlib import Path
import math
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .world import ROOT, actor_pose, movable_pose, number
from .sensor_alignment import camera_mount


def tag(parent, element, value=None, **attrs):
    out = ET.SubElement(parent, element, **attrs)
    if value is not None:
        out.text = str(value)
    return out


def rpy(quat):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected')
        return Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]]).as_euler('xyz')


def pose(parent, position, angles=(0, 0, 0), relative_to=None):
    return tag(parent, 'pose', number([*position, *angles]), **({'relative_to': relative_to} if relative_to else {}))


def shape(parent, kind, size, mesh=None):
    g = tag(parent, 'geometry')
    if kind == 'mesh':
        tag(tag(g, 'mesh'), 'uri', Path(mesh).resolve().as_uri())
    elif kind in ('box', 'ellipsoid'):
        tag(tag(g, 'box'), 'size', number(np.asarray(size) * 2))
    elif kind == 'plane':
        plane = tag(g, 'plane')
        tag(plane, 'normal', '0 0 1')
        tag(plane, 'size', number(np.asarray(size[:2]) * 2))
    elif kind == 'sphere':
        tag(tag(g, 'sphere'), 'radius', size[0])
    elif kind in ('cylinder', 'capsule'):
        c = tag(g, 'cylinder')
        tag(c, 'radius', size[0])
        tag(c, 'length', size[1] * 2)
    else:
        raise ValueError(f'Unsupported SDF geometry: {kind}')


def geometry(link, name, kind, pos, size, color, angles=(0, 0, 0), mesh=None, collision=True, visual=True):
    if visual:
        v = tag(link, 'visual', name=name)
        pose(v, pos, angles)
        shape(v, kind, size, mesh)
        mat = tag(v, 'material')
        tag(mat, 'ambient', number(color))
        tag(mat, 'diffuse', number(color))
    if collision:
        c = tag(link, 'collision', name=name)
        pose(c, pos, angles)
        shape(c, kind, size, mesh)
        friction = tag(tag(c, 'surface'), 'friction')
        ode = tag(friction, 'ode')
        tag(ode, 'mu', 1.0)
        tag(ode, 'mu2', 1.0)


def export_robot(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meshes = folder / 'meshes'
    meshes.mkdir(exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/unitree_go2/go2.xml'))
    mesh_files = {}
    for i in range(m.nmesh):
        file = meshes / f'{m.mesh(i).name}.obj'
        vertices = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        faces = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        with file.open('w') as stream:
            stream.write('o ' + m.mesh(i).name + '\n')
            for v in vertices:
                stream.write('v ' + number(v) + '\n')
            for f in faces:
                stream.write('f ' + ' '.join(str(int(x) + 1) for x in f) + '\n')
        mesh_files[i] = file
    model = ET.Element('model', name='go2')
    tag(model, 'self_collide', 'false')
    urdf = ET.Element('robot', name='go2')
    for i in range(1, m.nbody):
        name = m.body(i).name
        link = tag(model, 'link', name=name)
        parent = m.body(int(m.body_parentid[i])).name
        pose(link, m.body_pos[i] if i > 1 else [0, 0, 0], rpy(m.body_quat[i]), parent if i > 1 else '__model__')
        inertia_R = Rotation.from_quat(m.body_iquat[i][[1, 2, 3, 0]]).as_matrix()
        inertia = inertia_R @ np.diag(m.body_inertia[i]) @ inertia_R.T
        inertial = tag(link, 'inertial')
        pose(inertial, m.body_ipos[i])
        tag(inertial, 'mass', m.body_mass[i])
        tensor = tag(inertial, 'inertia')
        values = {key: float(inertia[a, b]) for key, a, b in [('ixx', 0, 0), ('iyy', 1, 1), ('izz', 2, 2), ('ixy', 0, 1), ('ixz', 0, 2), ('iyz', 1, 2)]}
        for key, value in values.items():
            tag(tensor, key, value)
        ul = tag(urdf, 'link', name=name)
        ui = tag(ul, 'inertial')
        tag(ui, 'origin', xyz=number(m.body_ipos[i]), rpy='0 0 0')
        tag(ui, 'mass', value=str(m.body_mass[i]))
        tag(ui, 'inertia', **{k: str(v) for k, v in values.items()})
        for g in range(m.body_geomadr[i], m.body_geomadr[i] + m.body_geomnum[i]):
            kind = {2: 'sphere', 5: 'cylinder', 6: 'box', 7: 'mesh'}[int(m.geom_type[g])]
            visual = m.geom_group[g] == 2
            collision = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            mesh = mesh_files.get(int(m.geom_dataid[g])) if kind == 'mesh' else None
            material = int(m.geom_matid[g])
            color = m.mat_rgba[material] if material >= 0 else m.geom_rgba[g]
            geometry(link, f'geom_{g}', kind, m.geom_pos[g], m.geom_size[g], color, rpy(m.geom_quat[g]), mesh, collision, visual)
            for t, enabled in [('visual', visual), ('collision', collision)]:
                if not enabled:
                    continue
                ug = tag(ul, t)
                tag(ug, 'origin', xyz=number(m.geom_pos[g]), rpy=number(rpy(m.geom_quat[g])))
                gs = tag(ug, 'geometry')
                if kind == 'mesh':
                    tag(gs, 'mesh', filename=str(mesh.resolve()))
                elif kind == 'box':
                    tag(gs, 'box', size=number(m.geom_size[g] * 2))
                elif kind == 'sphere':
                    tag(gs, 'sphere', radius=str(m.geom_size[g][0]))
                else:
                    tag(gs, 'cylinder', radius=str(m.geom_size[g][0]), length=str(m.geom_size[g][1] * 2))
        if i > 1:
            j = int(m.body_jntadr[i])
            jname = m.joint(j).name
            joint = tag(model, 'joint', name=jname, type='revolute')
            tag(joint, 'parent', parent)
            tag(joint, 'child', name)
            pose(joint, m.jnt_pos[j], relative_to=name)
            axis = tag(joint, 'axis')
            tag(axis, 'xyz', number(m.jnt_axis[j]))
            limit = tag(axis, 'limit')
            for key, value in [('lower', m.jnt_range[j, 0]), ('upper', m.jnt_range[j, 1]), ('effort', 23.5), ('velocity', 30)]:
                tag(limit, key, value)
            dynamics = tag(axis, 'dynamics')
            tag(dynamics, 'damping', 0)
            tag(dynamics, 'friction', 0)
            uj = tag(urdf, 'joint', name=jname, type='revolute')
            tag(uj, 'parent', link=parent)
            tag(uj, 'child', link=name)
            tag(uj, 'origin', xyz=number(m.body_pos[i]), rpy=number(rpy(m.body_quat[i])))
            tag(uj, 'axis', xyz=number(m.jnt_axis[j]))
            tag(uj, 'limit', lower=str(m.jnt_range[j, 0]), upper=str(m.jnt_range[j, 1]), effort='23.5', velocity='30')
    ET.indent(urdf)
    ET.ElementTree(urdf).write(folder / 'go2.urdf', encoding='unicode', xml_declaration=True)
    return model


def add_camera(link, name, topic, position, angles, width, height, hz, hfov, depth=True):
    sensor = tag(link, 'sensor', name=name, type='rgbd_camera' if depth else 'camera')
    pose(sensor, position, angles)
    tag(sensor, 'topic', topic)
    tag(sensor, 'update_rate', hz)
    tag(sensor, 'always_on', 'true')
    camera = tag(sensor, 'camera')
    tag(camera, 'horizontal_fov', hfov)
    image = tag(camera, 'image')
    tag(image, 'width', width)
    tag(image, 'height', height)
    tag(image, 'format', 'R8G8B8')
    clip = tag(camera, 'clip')
    tag(clip, 'near', .05)
    tag(clip, 'far', 120)
    return camera


def generate_world(layout, cfg, output, control_socket, sensor_socket, plugin_path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    root = ET.Element('sdf', version='1.8')
    world = tag(root, 'world', name='go2_lab')
    physics = tag(world, 'physics', name='dart', type='ignored')
    tag(physics, 'max_step_size', cfg['simulation']['timestep'])
    tag(physics, 'real_time_factor', 1)
    for library, name in [('physics', 'Physics'), ('user-commands', 'UserCommands'), ('scene-broadcaster', 'SceneBroadcaster')]:
        tag(world, 'plugin', filename=f'ignition-gazebo-{library}-system', name=f'ignition::gazebo::systems::{name}')
    sensors = tag(world, 'plugin', filename='ignition-gazebo-sensors-system', name='ignition::gazebo::systems::Sensors')
    tag(sensors, 'render_engine', 'ogre2')
    lighting = layout.get('lighting', {})
    scene = tag(world, 'scene')
    tag(scene, 'ambient', lighting.get('gazebo_ambient', '.5 .5 .5 1'))
    tag(scene, 'background', lighting.get('gazebo_background', '.12 .17 .23 1'))
    tag(scene, 'shadows', 'true')
    light = tag(world, 'light', name='sun', type='directional')
    pose(light, [0, 0, 10])
    tag(light, 'diffuse', lighting.get('gazebo_diffuse', '.8 .8 .8 1'))
    tag(light, 'direction', lighting.get('gazebo_direction', '-.3 .2 -1'))
    tag(light, 'cast_shadows', 'true')
    for obj in layout['geometries']:
        model = tag(world, 'model', name=obj['name'])
        tag(model, 'static', 'true')
        link = tag(model, 'link', name='body')
        geometry(
            link, 'geometry', obj['kind'], obj['position_m'], obj['size_m'], obj['rgba'],
            np.deg2rad(obj.get('rpy_deg', [0, 0, 0])),
            collision=not obj.get('visual_only', False),
        )
    robot = export_robot(output / 'robot')
    world.append(robot)
    route = layout['robot_route_m']
    delta = np.asarray(route[1]) - route[0]
    pose(robot, [*route[0], .34], [0, 0, math.atan2(delta[1], delta[0])])
    base = robot.find("link[@name='base']")
    c, l = cfg['camera'], cfg['lidar']
    hz = cfg['simulation']['sensor_hz']
    hfov = 2 * math.atan(c['width'] / c['height'] * math.tan(math.radians(c['vertical_fov_deg']) / 2))
    if 'intrinsics' in c:
        hfov = 2 * math.atan(c['width'] / (2 * c['intrinsics']['fx']))
    color_position, color_rotation = camera_mount(c, 'color')
    camera = add_camera(base, 'd435i', '/twin/rgbd', color_position, Rotation.from_matrix(color_rotation).as_euler('xyz'), c['width'], c['height'], c.get('update_rate_hz', hz), hfov)
    camera.find('clip/near').text = str(c['near'])
    camera.find('clip/far').text = str(c['far'])
    if 'intrinsics' in c:
        intr = tag(tag(camera, 'lens'), 'intrinsics')
        for key in ('fx', 'fy', 'cx', 'cy'):
            tag(intr, key, c['intrinsics'][key])
        tag(intr, 's', 0)
    if c.get('raw_depth'):
        d = c['raw_depth']
        depth_position, depth_rotation = camera_mount(c, 'depth')
        raw = add_camera(base, 'd435i_depth', '/twin/depth_raw', depth_position, Rotation.from_matrix(depth_rotation).as_euler('xyz'), d['width'], d['height'], d['update_rate_hz'], 2 * math.atan(d['width'] / (2 * d['intrinsics']['fx'])))
        raw.find('clip/near').text = str(c['near'])
        raw.find('clip/far').text = str(c['far'])
        ki = tag(tag(raw, 'lens'), 'intrinsics')
        for key in ('fx', 'fy', 'cx', 'cy'):
            tag(ki, key, d['intrinsics'][key])
        tag(ki, 's', 0)
    laser = tag(base, 'sensor', name='mid360', type='gpu_lidar')
    pose(laser, l['position'], np.deg2rad(l['rpy_deg']))
    tag(laser, 'topic', '/twin/lidar')
    tag(laser, 'update_rate', l.get('update_rate_hz', hz))
    ray = tag(laser, 'lidar')
    scan = tag(ray, 'scan')
    for axis, samples, lo, hi in [('horizontal', l['horizontal_samples'], -math.pi, math.pi), ('vertical', l['vertical_samples'], *np.deg2rad(l['vertical_fov_deg']))]:
        ax = tag(scan, axis)
        tag(ax, 'samples', samples)
        tag(ax, 'resolution', 1)
        tag(ax, 'min_angle', lo)
        tag(ax, 'max_angle', hi)
    ranges = tag(ray, 'range')
    tag(ranges, 'min', l['min_range'])
    tag(ranges, 'max', l['max_range'])
    tag(ranges, 'resolution', .01)
    noise = tag(ray, 'noise')
    tag(noise, 'type', 'gaussian')
    tag(noise, 'mean', 0)
    tag(noise, 'stddev', l['noise_std'])
    view = tag(world, 'model', name='overview')
    tag(view, 'static', 'true')
    viewlink = tag(view, 'link', name='camera')
    ov = layout.get('overview_camera', {})
    ov_pos = ov.get('position_m', [-13, -12, 15])
    ov_rpy = [math.radians(v) for v in ov.get('rpy_deg', [0, 43, 43])]
    ov_fov = math.radians(ov.get('hfov_deg', 75))
    add_camera(viewlink, 'overview', '/twin/overview/image', ov_pos, ov_rpy, 960, 540, hz, ov_fov, False)
    controller = tag(world, 'plugin', filename=str(Path(plugin_path).resolve()), name='go2::TwinSystem')
    tag(controller, 'control_socket', control_socket)
    tag(controller, 'sensor_socket', sensor_socket)
    policy = yaml.safe_load((ROOT / 'assets/rl_sar/policy/go2/base.yaml').read_text())['go2']
    for name, initial in zip(policy['joint_names'], policy['default_dof_pos']):
        joint = tag(controller, 'joint', name=name)
        tag(joint, 'initial', initial)
    for spec in layout['actors']:
        model = tag(world, 'model', name=spec['name'])
        tag(model, 'static', 'true')
        p, yaw = actor_pose(spec, 0)
        pose(model, p, [0, 0, yaw])
        link = tag(model, 'link', name='body')
        style = spec.get('style', '')
        if spec['kind'] == 'person':
            if style == 'indoor_staff':
                geometry(link, 'torso', 'cylinder', [0, 0, 1.12], [.18, .30], [.05, .24, .82, 1])
                geometry(link, 'head', 'sphere', [0, 0, 1.64], [.13], [.76, .63, .52, 1])
                geometry(link, 'hair', 'sphere', [0, 0, 1.70], [.12], [.16, .13, .11, 1])
                geometry(link, 'clipboard', 'box', [.20, .06, 1.06], [.02, .11, .14], [.86, .88, .90, 1])
                for side in [-1, 1]:
                    geometry(link, f'leg{side}', 'cylinder', [0, side * .11, .40], [.072, .40], [.42, .45, .49, 1])
                    geometry(link, f'arm{side}', 'cylinder', [0, side * .22, 1.06], [.06, .26], [.05, .24, .82, 1])
            elif style == 'outdoor_visitor':
                geometry(link, 'torso', 'cylinder', [0, 0, 1.12], [.20, .30], [.06, .50, .96, 1])
                geometry(link, 'head', 'sphere', [0, 0, 1.65], [.14], [.74, .60, .48, 1])
                geometry(link, 'hat_brim', 'cylinder', [0, 0, 1.76], [.22, .025], [.90, .86, .28, 1])
                geometry(link, 'hat_top', 'sphere', [0, 0, 1.79], [.13], [.90, .86, .28, 1])
                geometry(link, 'pack', 'box', [-.23, 0, 1.16], [.09, .15, .21], [.22, .27, .26, 1])
                for side in [-1, 1]:
                    geometry(link, f'leg{side}', 'cylinder', [0, side * .12, .40], [.075, .40], [.32, .30, .24, 1])
                    geometry(link, f'arm{side}', 'cylinder', [0, side * .24, 1.06], [.065, .26], [.06, .50, .96, 1])
            else:
                geometry(link, 'torso', 'cylinder', [0, 0, 1.12], [.19, .3], [.04, .38, .94, 1])
                geometry(link, 'head', 'sphere', [0, 0, 1.65], [.14], [.74, .60, .48, 1])
                for side in [-1, 1]:
                    geometry(link, f'leg{side}', 'cylinder', [0, side * .12, .4], [.075, .4], [.12, .12, .14, 1])
        else:
            if style == 'indoor_trolley':
                geometry(link, 'load', 'box', [.06, 0, .48], [.34, .24, .24], [.98, .44, .04, 1])
                geometry(link, 'deck', 'box', [0, 0, .18], [.46, .31, .04], [.76, .79, .82, 1])
                geometry(link, 'handle_l', 'cylinder', [-.42, -.26, .54], [.022, .36], [.68, .72, .75, 1])
                geometry(link, 'handle_r', 'cylinder', [-.42, .26, .54], [.022, .36], [.68, .72, .75, 1])
                geometry(link, 'handle_bar', 'box', [-.42, 0, .88], [.025, .28, .025], [.32, .36, .40, 1])
                for x in [-.32, .32]:
                    for y in [-.24, .24]:
                        geometry(link, f'wheel{x}{y}', 'cylinder', [x, y, .08], [.07, .03], [.16, .18, .20, 1], [math.pi / 2, 0, 0])
            elif style == 'outdoor_ugv':
                geometry(link, 'load', 'box', [0, 0, .62], [.42, .30, .30], [1, .28, .03, 1])
                geometry(link, 'deck', 'box', [0, 0, .24], [.50, .35, .07], [.20, .24, .26, 1])
                geometry(link, 'bumper_f', 'box', [.51, 0, .24], [.04, .34, .05], [.36, .40, .42, 1])
                geometry(link, 'beacon', 'cylinder', [.18, 0, .99], [.065, .07], [.92, .94, .92, 1])
                for x in [-.34, .34]:
                    for y in [-.32, .32]:
                        geometry(link, f'wheel{x}{y}', 'cylinder', [x, y, .14], [.14, .05], [.08, .09, .10, 1], [math.pi / 2, 0, 0])
            else:
                geometry(link, 'load', 'box', [0, 0, .58], [.38, .27, .3], [1, .25, .025, 1])
                geometry(link, 'deck', 'box', [0, 0, .22], [.46, .33, .05], [.18, .2, .23, 1])
                for x in [-.3, .3]:
                    for y in [-.26, .26]:
                        geometry(link, f'wheel{x}{y}', 'cylinder', [x, y, .12], [.1, .04], [.06, .07, .08, 1], [math.pi / 2, 0, 0])
        actor = tag(controller, 'actor', name=spec['name'])
        for key in ['center', 'radius', 'period', 'phase', 'speed_mps']:
            if key in spec:
                tag(actor, key, number(spec[key]) if isinstance(spec[key], list) else spec[key])
        for point in spec.get('waypoints_m', []):
            tag(actor, 'waypoint', number(point))
    for obs in layout.get('movable_obstacles', []):
        model = tag(world, 'model', name=obs['name'])
        tag(model, 'static', 'true')
        p, yaw, _, _ = movable_pose(obs, 0)
        pose(model, [p[0], p[1], 0.0], [0, 0, yaw])
        link = tag(model, 'link', name='body')
        sx, sy, sz = obs['size_m']
        rgba = obs.get('rgba', [0.42, 0.72, 0.36, 1.0])
        geometry(link, 'crate', 'box', [0, 0, sz], [sx, sy, sz], rgba)
        geometry(link, 'frame', 'box', [0, 0, sz * 1.92], [sx * 1.04, sy * 1.04, 0.04], [0.22, 0.27, 0.30, 1.0])
        geometry(link, 'pallet', 'box', [0, 0, 0.06], [sx * 1.05, sy * 1.05, 0.06], [0.28, 0.24, 0.20, 1.0])
        mtag = tag(controller, 'movable', name=obs['name'])
        tag(mtag, 'cycle_s', obs.get('cycle_s', 0.0))
        for st in obs['states']:
            stag = tag(mtag, 'state')
            tag(stag, 'start_s', st['start_s'])
            tag(stag, 'x', st['position_m'][0])
            tag(stag, 'y', st['position_m'][1])
            tag(stag, 'z', st['position_m'][2])
            tag(stag, 'yaw', math.radians(float(st.get('yaw_deg', 0.0))))
    ET.indent(root)
    path = output / 'world.sdf'
    ET.ElementTree(root).write(path, encoding='unicode', xml_declaration=True)
    return path
