from __future__ import annotations

import math
import numpy as np
import mujoco
from .world import build_world, settings, actor_specs, actor_pose, SCENES
from .locomotion import Locomotion, RouteFollower
from .sensors import Sensors
from .perception import detect_rgb, fuse, Tracker, annotate
from .mapping import OccupancyMap
from .modeling import SceneHistory
from .layouts import load_scene, scene_summary
from .separation import SeparationMonitor

class Simulation:
    def __init__(self, scene='corridor', module='all', config=None, render=True, environment=None, scene_directory=None):
        self.environment=environment
        if environment and module!=environment['module']:
            raise ValueError('The environment module is fixed by its profile')
        self.scene = scene; self.module = module; self.cfg = settings(config)
        self.engine='MuJoCo'
        self.layout = load_scene(scene, scene_directory)
        self.cfg['mapping']['bounds'] = self.layout['bounds_m']
        self.model = mujoco.MjModel.from_xml_string(build_world(scene, self.cfg, self.layout))
        self.data = mujoco.MjData(self.model)
        self.control = Locomotion(self.model, self.data)
        self.route = RouteFollower(self.cfg['simulation']['robot_speed'], self.layout['robot_route_m'])
        self.data.qpos[:3] = [*self.route.points[0], .34]
        initial_direction = self.route.points[1] - self.route.points[0]
        initial_yaw = math.atan2(initial_direction[1], initial_direction[0])
        self.data.qpos[3:7] = [math.cos(initial_yaw/2), 0, 0, math.sin(initial_yaw/2)]
        self.actors = self.layout['actors']
        self.separation=SeparationMonitor(self.layout)
        self.mocap_ids = [self.model.body_mocapid[self.model.body(s['name']).id] for s in self.actors]
        self._update_actors()
        mujoco.mj_forward(self.model, self.data)
        self.sensors = Sensors(self.model, self.cfg) if render else None
        self.tracker = Tracker()
        self.mapping = OccupancyMap(self.cfg['mapping'])
        self.history = SceneHistory(self.mapping.grid.shape)
        self.scene_reference=[dict(name=self.model.geom(i).name,geometry_type=int(self.model.geom_type[i]),position=self.model.geom_pos[i].tolist(),half_size=self.model.geom_size[i].tolist(),role='structure' if self.model.geom(i).name.startswith(('wall','floor')) else 'fixed_obstacle') for i in range(self.model.ngeom) if self.model.geom_bodyid[i]==0]
        self.distance = 0.
        self.previous_xy = self.data.qpos[:2].copy()
        self.min_height = float('inf'); self.max_tilt = 0.
        self.max_tracks = 0; self.fused_total = 0; self.frames = 0
        self.robot_trail = []

    def _update_actors(self):
        for spec, mid in zip(self.actors, self.mocap_ids):
            p, yaw = actor_pose(spec, self.data.time)
            self.data.mocap_pos[mid] = p
            self.data.mocap_quat[mid] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]

    def physics(self, seconds):
        steps = round(seconds / self.model.opt.timestep)
        for _ in range(steps):
            self._update_actors()
            q = self.data.qpos[3:7]
            yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
            command = self.route.command(self.data.qpos, yaw) if self.data.time > 1 else np.zeros(3)
            self.control.step(command)
            self.separation.check(self.data.qpos[:2],self.data.mocap_pos[self.mocap_ids])
            height = float(self.data.qpos[2])
            tilt = math.acos(np.clip(1-2*(q[1]**2+q[2]**2), -1, 1))
            self.min_height = min(self.min_height, height); self.max_tilt = max(self.max_tilt, tilt)
            if height < .13 or tilt > 1.1 or not np.isfinite(self.data.qpos).all():
                raise RuntimeError(f'Go2 fell at t={self.data.time:.2f}, height={height:.3f}, tilt={tilt:.3f}; simulation stopped')
        mujoco.mj_forward(self.model, self.data)
        self.distance += float(np.linalg.norm(self.data.qpos[:2] - self.previous_xy))
        self.previous_xy = self.data.qpos[:2].copy()

    def tick(self):
        dt = 1/self.cfg['simulation']['sensor_hz']
        self.physics(dt)
        frame = self.sensors.capture(self.model, self.data)
        return self.process_frame(frame, self.sensors.overview_image(self.data))

    def process_frame(self, frame, overview):
        dt = max(.001,frame.time-self.last_frame_time) if hasattr(self,'last_frame_time') else 1/self.cfg['simulation']['sensor_hz']
        self.last_frame_time=frame.time
        detections = fuse(frame, detect_rgb(frame.rgb))
        tracks = self.tracker.update(detections, frame.time)
        changes=None
        if self.module != 'fusion':
            self.mapping.update(frame.points, frame.lidar_origin, tracks, dt)
            changes=self.history.update(self.mapping.occupancy(),tracks,frame.time)
        self.frames += 1
        fused_count = sum(d.source == 'rgbd+lidar' for d in detections)
        self.fused_total += fused_count
        self.max_tracks = max(self.max_tracks, sum(tr['observed'] for tr in tracks))
        q = self.data.qpos[3:7]
        yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
        self.robot_trail.append(self.data.qpos[:2].tolist()); self.robot_trail = self.robot_trail[-1000:]
        # Truth is exposed only as an explicitly labelled evaluation channel.
        truth = [dict(name=s['name'], kind=s['kind'], position=actor_pose(s, frame.time)[0].tolist()) for s in self.actors]
        observations=[dict(kind=d.kind,bbox=d.bbox,position=d.position.tolist() if d.position is not None else None,source=d.source,lidar_points=d.lidar_count,track_id=d.track_id) for d in detections]
        state = dict(scene=self.scene, scene_name=self.layout['name'], module=self.module, time=frame.time,environment=self.environment,
            scene_layout=scene_summary(self.layout),
            robot=dict(position=self.data.qpos[:3].tolist(), quaternion=q.tolist(), yaw=yaw, distance=self.distance, trail=self.robot_trail.copy(), route=self.route.points.tolist(), waypoint=self.route.index, laps=self.route.laps),
            tracks=tracks, observations=observations, detections=len(detections), fused=fused_count, point_count=len(frame.points), actor_count=len(self.actors),changes=changes,
            map=dict(bounds=self.mapping.bounds, resolution=self.mapping.resolution, observed_cells=int(self.mapping.observed.sum())),
            evaluation_truth=truth, sensor=dict(width=frame.rgb.shape[1], height=frame.rgb.shape[0], hz=self.cfg['simulation']['sensor_hz']),
            point_preview=frame.points[::max(1, len(frame.points)//1800)].round(3).tolist(),
            metrics=self.metrics())
        state['separation']=self.separation.status()
        return frame, state, {'overview': overview, 'rgb': frame.rgb, 'fusion': annotate(frame, detections), 'map': self.mapping.image()}

    def metrics(self):
        return dict(frames=self.frames, distance_m=round(self.distance, 3), min_base_height_m=round(self.min_height, 3) if math.isfinite(self.min_height) else None, max_tilt_deg=round(math.degrees(self.max_tilt), 2), max_observed_tracks=self.max_tracks, fused_detections=self.fused_total)

    def close(self):
        if self.sensors:
            self.sensors.close()
