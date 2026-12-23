"""Native Gazebo physics/sensors session sharing the core base and environment pipelines."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import math
import os
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time

import mujoco
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from .gazebo_world import generate_world
from .layouts import load_scene
from .locomotion import RouteFollower
from .sensors import SensorFrame
from .simulation import Simulation, build_scene_reference
from .world import ROOT, settings, rotation
from .sensor_alignment import camera_mount, color_from_depth, intrinsics, OPTICAL_TO_LINK, select_capture
from ..real_data import align_depth
from .separation import SeparationMonitor


def receive(sock, length):
    parts = []
    while length:
        part = sock.recv(length)
        if not part:
            raise EOFError('Gazebo closed its runtime connection')
        parts.append(part)
        length -= len(part)
    return b''.join(parts)


class GazeboSession(Simulation):
    def __init__(self, scene, module, config=None, render=True, environment=None, scene_directory=None):
        if environment and module != environment['module']:
            raise ValueError('The environment module is fixed')
        if not shutil.which('ign'):
            raise RuntimeError('Gazebo Fortress is not installed; see scripts/install_gazebo.sh')
        plugin = ROOT / 'gazebo/build/libgo2_twin.so'
        if not plugin.is_file():
            raise RuntimeError('Build Gazebo plugin first: bash scripts/build_gazebo.sh')
        self.scene = scene
        self.module = module
        self.environment = environment
        self.cfg = settings(config or ROOT / 'configs/sensors_gazebo.yaml')
        self.engine = 'Gazebo Fortress 6'
        self.layout = load_scene(scene, scene_directory, environment=environment)
        self.cfg['mapping']['bounds'] = self.layout['bounds_m']
        self.actors = self.layout['actors']
        self.movable_obstacles = self.layout.get('movable_obstacles', [])
        self.movable_shift = 0
        self.scene_reference = build_scene_reference(self.layout)
        self.visited_zones = set()
        self.separation = SeparationMonitor(self.layout)
        self.route = RouteFollower(self.cfg['simulation']['robot_speed'], self.layout['robot_route_m'])
        self._init_pipelines()
        self.distance = 0.
        self.min_height = float('inf')
        self.max_tilt = 0.
        self.max_tracks = 0
        self.fused_total = 0
        self.frames = 0
        self.robot_trail = []
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/unitree_go2/go2.xml'))
        self.data = SimpleNamespace(
            time=0., qpos=np.zeros(self.model.nq), qvel=np.zeros(self.model.nv),
            xmat=np.tile(np.eye(3).ravel(), (self.model.nbody, 1)),
        )
        self.data.qpos[:3] = [*self.route.points[0], .34]
        self.data.qpos[3] = 1
        self.previous_xy = self.route.points[0].copy()
        folder = ROOT / 'assets/rl_sar/policy/go2'
        self.policy_cfg = yaml.safe_load((folder / 'robot_lab/config.yaml').read_text())['go2/robot_lab']
        self.names = yaml.safe_load((folder / 'base.yaml').read_text())['go2']['joint_names']
        self.qidx = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.names])
        self.vidx = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.names])
        torch.set_num_threads(1)
        self.policy = torch.jit.load(str(folder / 'robot_lab/policy.pt'), map_location='cpu').eval()
        self.action = np.zeros(12)
        self.target = np.array(self.policy_cfg['default_dof_pos'])
        self.last_policy = -1.
        self.rng = np.random.default_rng(self.cfg['simulation']['seed'])
        self.samples = {k: deque(maxlen=12) for k in (1, 2, 3, 4, 5, 6, 7)}
        self.states = deque(maxlen=1000)
        self.depth_channel = 6 if self.cfg['camera'].get('raw_depth') else 2
        self.lidar_tolerance = self.cfg['simulation'].get('lidar_association_tolerance_seconds', .015)
        self.packet_timing = {}
        self.condition = threading.Condition()
        self.stopping = threading.Event()
        self.failure = None
        self.follow = False
        self.last_stamp = -1.
        self.temp = Path(tempfile.mkdtemp(prefix='go2-gz-', dir='/tmp'))
        self.connections = []
        self.listeners = []
        self.threads = []
        self.process = None
        self.log_path = self.temp / 'gazebo.log'
        self.log = self.log_path.open('w')
        self.env = os.environ.copy()
        self.env['IGN_PARTITION'] = f'go2_{os.getpid()}_{self.temp.name}'
        self.env['GZ_PARTITION'] = self.env['IGN_PARTITION']
        self.env['IGN_GAZEBO_RESOURCE_PATH'] = str(self.temp)
        self.env['GZ_SIM_RESOURCE_PATH'] = str(self.temp)
        try:
            self._listen(self.temp / 'control.sock', self._control)
            self._listen(self.temp / 'sensors.sock', self._sensors)
            path = generate_world(self.layout, self.cfg, self.temp / 'world', str(self.temp / 'control.sock'), str(self.temp / 'sensors.sock'), plugin)
            self.world_path = path
            self.process = subprocess.Popen(
                ['ign', 'gazebo', '-s', '-r', '--headless-rendering', '-v', '2', str(path)],
                env=self.env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        except Exception:
            self.close()
            raise

    def trigger_movable_shift(self):
        info = super().trigger_movable_shift()
        if info['shifted']:
            try:
                subprocess.run(
                    ['ign', 'topic', '-t', '/twin/movable_shift', '-m', 'ignition.msgs.Int32', '-p', f'data: {self.movable_shift}'],
                    env=self.env, capture_output=True, text=True, timeout=3, check=False,
                )
            except OSError:
                pass
        return info

    def _listen(self, path, handler):
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        listener.listen(1)
        listener.settimeout(1)
        self.listeners.append(listener)

        def run():
            try:
                while not self.stopping.is_set():
                    try:
                        conn, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
                else:
                    return
                conn.settimeout(None)
                self.connections.append(conn)
                handler(conn)
            except (OSError, EOFError, ValueError, RuntimeError) as exc:
                if not self.stopping.is_set():
                    with self.condition:
                        self.failure = str(exc)
                        self.condition.notify_all()

        thread = threading.Thread(target=run, daemon=True)
        self.threads.append(thread)
        thread.start()

    def _control(self, conn):
        default = np.array(self.policy_cfg['default_dof_pos'])
        scale = np.array(self.policy_cfg['action_scale'])
        kp = np.array(self.policy_cfg['rl_kp'])
        kd = np.array(self.policy_cfg['rl_kd'])
        while not self.stopping.is_set():
            s = np.frombuffer(receive(conn, (38 + 3 * len(self.actors)) * 8), dtype='<f8').copy()
            if not np.isfinite(s).all():
                raise ValueError('Nonfinite Gazebo robot state')
            self.separation.check(s[1:3], s[38:].reshape(-1, 3))
            t = s[0]
            R = Rotation.from_quat(s[[5, 6, 7, 4]]).as_matrix()
            yaw = math.atan2(R[1, 0], R[0, 0])
            command = self.route.command(s[1:4], yaw) if t > 1 else np.zeros(3)
            if t - self.last_policy >= .02 - 1e-6:
                obs = np.concatenate([
                    s[11:14] * .25, R.T @ [0., 0., -1.], command,
                    s[14:26] - default, s[26:38] * .05, self.action,
                ]).astype(np.float32)
                with torch.inference_mode():
                    self.action = self.policy(torch.from_numpy(np.clip(obs, -100, 100)[None])).numpy().ravel()
                if not np.isfinite(self.action).all():
                    raise ValueError('Nonfinite policy output')
                self.action = np.clip(self.action, -100, 100)
                self.target = default + scale * self.action
                self.last_policy = t
            tau = np.clip(kp * (self.target - s[14:26]) - kd * s[26:38], -23.5, 23.5)
            conn.sendall(np.asarray(tau, dtype='<f8').tobytes())
            with self.condition:
                self.states.append(s)
                self.condition.notify_all()

    def _sensors(self, conn):
        while not self.stopping.is_set():
            magic, channel, stamp, w, h, step, length = struct.unpack('<IIdIIII', receive(conn, 32))
            if magic != 0x47325457 or channel not in self.samples or length > 128 * 1024 * 1024:
                raise ValueError('Invalid Gazebo sensor packet')
            raw = receive(conn, length)
            if channel in (5, 7):
                arr = np.frombuffer(raw, dtype='<f8').reshape(3, 3).copy()
                config = self.cfg['camera'] if channel == 5 else self.cfg['camera'].get('raw_depth', {})
                if (w, h) != (config.get('width'), config.get('height')):
                    raise ValueError('Gazebo CameraInfo resolution mismatch')
            elif channel == 3:
                arr = np.frombuffer(raw, dtype='<f4').reshape(-1, 3).copy()
            elif channel in (2, 6):
                arr = np.ndarray((h, w), dtype='<f4', buffer=raw, strides=(step, 4)).copy()
                arr[~np.isfinite(arr)] = 0
            else:
                arr = np.ndarray((h, w, 3), dtype=np.uint8, buffer=raw, strides=(step, 3, 1)).copy()
            with self.condition:
                self.samples[channel].append((stamp, arr))
                timing = self.packet_timing.setdefault(channel, dict(count=0, first=stamp, last=stamp))
                timing['count'] += 1
                timing['last'] = stamp
                self.condition.notify_all()

    def set_paused(self, paused):
        result = subprocess.run(
            ['ign', 'service', '-s', '/world/go2_lab/control', '--reqtype', 'ignition.msgs.WorldControl',
             '--reptype', 'ignition.msgs.Boolean', '--timeout', '3000', '--req', f'pause: {str(paused).lower()}'],
            env=self.env, capture_output=True, text=True, timeout=5,
        )
        if result.returncode or 'true' not in result.stdout:
            raise RuntimeError('Gazebo pause/resume failed: ' + result.stderr + result.stdout)

    def set_follow(self, follow):
        self.follow = follow

    def tick(self):
        deadline = time.monotonic() + 45
        with self.condition:
            while True:
                if self.failure:
                    raise RuntimeError(f'{self.failure}; log: {self.log_path}')
                if self.process.poll() is not None:
                    raise RuntimeError(f'Gazebo exited; log: {self.log_path}')
                if self.samples[5] and (self.depth_channel == 2 or self.samples[7]):
                    capture = select_capture(self.samples, self.states, self.last_stamp, self.depth_channel, self.lidar_tolerance)
                    if capture:
                        stamp, rgb, matches, state, lidar_state = capture
                        self.last_stamp = stamp
                        break
                if time.monotonic() > deadline:
                    raise RuntimeError(f'Gazebo sensor synchronization timed out; channels={[(k, len(v)) for k, v in self.samples.items()]}; log: {self.log_path}')
                self.condition.wait(.1)
        depth = matches[self.depth_channel][1]
        local_points = matches[3][1]
        overview = matches[4][1]
        physical_state = state
        sync_error = max(abs(item[0] - stamp) for item in matches.values())
        pose_error = abs(state[0] - stamp)
        self.data.time = stamp
        self.data.qpos[:7] = state[1:8]
        self.data.qpos[self.qidx] = state[14:26]
        self.data.qvel[:6] = state[8:14]
        self.data.qvel[self.vidx] = state[26:38]
        R = Rotation.from_quat(state[[5, 6, 7, 4]]).as_matrix()
        self.data.xmat[self.model.body('base').id] = R.ravel()
        self.distance += float(np.linalg.norm(state[1:3] - self.previous_xy))
        self.previous_xy = state[1:3].copy()
        self.min_height = min(self.min_height, float(state[3]))
        self.max_tilt = max(self.max_tilt, math.acos(np.clip(R[2, 2], -1, 1)))
        if state[3] < .13 or self.max_tilt > 1.1:
            raise RuntimeError(f'Go2 fell in Gazebo at {stamp:.2f}s; log: {self.log_path}')
        c, l = self.cfg['camera'], self.cfg['lidar']
        origin = state[1:4]
        lidar_base_R = Rotation.from_quat(lidar_state[[5, 6, 7, 4]]).as_matrix()
        lidar_R = lidar_base_R @ rotation(l['rpy_deg'])
        lidar_origin = lidar_state[1:4] + lidar_base_R @ l['position']
        camera_position, camera_rotation = camera_mount(c, 'color')
        optical_R = R @ camera_rotation @ OPTICAL_TO_LINK
        camera_origin = origin + R @ camera_position
        f = c['height'] / (2 * np.tan(np.deg2rad(c['vertical_fov_deg']) / 2))
        K = np.array([[f, 0, (c['width'] - 1) / 2], [0, f, (c['height'] - 1) / 2], [0, 0, 1.]])
        if 'intrinsics' in c:
            k = c['intrinsics']
            K = np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1.]])
        reported_K = self.samples[5][-1][1]
        if 'intrinsics' in c and not np.allclose(reported_K, K, atol=1e-5, rtol=0):
            raise RuntimeError(f'Gazebo CameraInfo differs from configured intrinsics: {reported_K.tolist()}')
        K = reported_K.copy()
        depth = depth.copy()
        valid = (depth >= c['near']) & (depth <= c['far'])
        depth += self.rng.normal(0, c['depth_noise_std'], depth.shape).astype(np.float32)
        depth[~valid] = 0
        raw_depth = None
        raw_K = None
        if self.depth_channel == 6:
            d = c['raw_depth']
            raw_K = self.samples[7][-1][1].copy()
            if not np.allclose(raw_K, intrinsics(d), atol=1e-5, rtol=0):
                raise RuntimeError('Gazebo raw depth CameraInfo differs from measured intrinsics')
            scale = d['depth_scale_m']
            raw_depth = (np.rint(depth / scale) * scale).astype(np.float32)
            di = dict(K=raw_K, D=np.array(d['distortion_coefficients']), model=d['distortion_model'], width=d['width'], height=d['height'])
            ci = dict(K=K, D=np.array(c['distortion_coefficients']), model=c['distortion_model'], width=c['width'], height=c['height'])
            depth = align_depth(raw_depth, di, ci, color_from_depth(c), rectified=True)
        ranges = np.linalg.norm(local_points, axis=1)
        local_points = local_points[(ranges >= l['min_range']) & (ranges <= l['max_range'])]
        frame = SensorFrame(stamp, rgb, depth, local_points @ lidar_R.T + lidar_origin, lidar_origin, lidar_R, camera_origin, optical_R, K)
        frame.timestamps = dict(rgb=stamp, depth=matches[self.depth_channel][0], lidar=matches[3][0])
        frame.raw_depth = raw_depth
        frame.raw_depth_K = raw_K
        frame.lidar_base_pose = lidar_state[1:8].copy()
        gz_truth = [
            dict(name=a['name'], kind=a['kind'], position=physical_state[38 + 3 * i:41 + 3 * i].tolist())
            for i, a in enumerate(self.actors)
        ]
        frame, state, images = self.process_frame(frame, rgb if self.follow else overview, truth_override=gz_truth)
        state['engine'] = 'Gazebo Fortress 6'
        state['runtime_log'] = str(self.log_path)
        state['sensor'].update(
            sync_error_seconds=sync_error, pose_error_seconds=pose_error, K=K.tolist(),
            intrinsics_source='Gazebo CameraInfo',
            camera_hz=c.get('update_rate_hz', self.cfg['simulation']['sensor_hz']),
            lidar_hz=l.get('update_rate_hz', self.cfg['simulation']['sensor_hz']),
        )
        state['sensor'].update(
            timestamps=frame.timestamps, association_tolerance_seconds=self.lidar_tolerance,
            lidar_pose_error_seconds=abs(lidar_state[0] - matches[3][0]),
            distortion_model=c.get('distortion_model', 'plumb_bob'),
            distortion_coefficients=c.get('distortion_coefficients', [0.] * 5),
            color_from_depth=color_from_depth(c).tolist() if raw_depth is not None else None,
            raw_depth=dict(width=raw_depth.shape[1], height=raw_depth.shape[0], K=raw_K.tolist(), intrinsics_source='Gazebo CameraInfo') if raw_depth is not None else None,
        )
        with self.condition:
            state['sensor']['native_rates_hz'] = {
                name: (t['count'] - 1) / (t['last'] - t['first']) if t['last'] > t['first'] else None
                for channel, name in [(1, 'rgb'), (3, 'lidar'), (self.depth_channel, 'depth')]
                if (t := self.packet_timing.get(channel))
            }
        state['truth_source'] = 'Gazebo entity poses; evaluation only'
        state['separation'] = self.separation.status()
        return frame, state, images

    def close(self):
        self.stopping.set()
        for sock in self.connections + self.listeners:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        for thread in self.threads:
            thread.join(timeout=1)
        self.log.close()
