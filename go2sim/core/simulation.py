"""Core MuJoCo simulation engine dispatching frames to dedicated environment pipelines."""
from __future__ import annotations

import math
import numpy as np
import mujoco
from .world import build_world, settings, actor_pose, movable_pose
from .locomotion import Locomotion, RouteFollower
from .sensors import Sensors
from .layouts import load_scene, scene_summary
from .separation import SeparationMonitor
from ..fusion_env.pipeline import FusionPipeline
from ..modeling_env.mapping import OccupancyMap
from ..modeling_env.modeling import SceneHistory
from ..modeling_env.pipeline import ModelingPipeline


def build_scene_reference(layout):
    return [
        dict(
            name=obj['name'],
            geometry_type=obj['kind'],
            position=obj['position_m'],
            half_size=obj['size_m'],
            role=obj['role'],
        )
        for obj in layout['geometries']
    ]


class Simulation:
    def __init__(self, scene='corridor', module='all', config=None, render=True, environment=None, scene_directory=None):
        self.environment = environment
        if environment and module != environment['module']:
            raise ValueError('The environment module is fixed by its profile')
        self.scene = scene
        self.module = module
        self.cfg = settings(config)
        self.engine = 'MuJoCo'
        self.layout = load_scene(scene, scene_directory, environment=environment)
        self.cfg['mapping']['bounds'] = self.layout['bounds_m']
        self.model = mujoco.MjModel.from_xml_string(build_world(scene, self.cfg, self.layout))
        self.data = mujoco.MjData(self.model)
        self.control = Locomotion(self.model, self.data)
        self.route = RouteFollower(self.cfg['simulation']['robot_speed'], self.layout['robot_route_m'])
        self.data.qpos[:3] = [*self.route.points[0], .34]
        initial_direction = self.route.points[1] - self.route.points[0]
        initial_yaw = math.atan2(initial_direction[1], initial_direction[0])
        self.data.qpos[3:7] = [math.cos(initial_yaw / 2), 0, 0, math.sin(initial_yaw / 2)]
        self.actors = self.layout['actors']
        self.movable_obstacles = self.layout.get('movable_obstacles', [])
        self.movable_shift = 0
        self.separation = SeparationMonitor(self.layout)
        self.mocap_ids = [self.model.body_mocapid[self.model.body(s['name']).id] for s in self.actors]
        self.movable_mocap_ids = [self.model.body_mocapid[self.model.body(obs['name']).id] for obs in self.movable_obstacles]
        self._update_actors()
        mujoco.mj_forward(self.model, self.data)
        self.sensors = Sensors(self.model, self.cfg) if render else None
        if self.sensors is not None:
            bounds = self.layout['bounds_m']
            span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])
            self.sensors.view.distance = max(18.0, span * 0.95)
        self._init_pipelines()
        self.scene_reference = build_scene_reference(self.layout)
        self.visited_zones = set()
        self.distance = 0.
        self.previous_xy = self.data.qpos[:2].copy()
        self.min_height = float('inf')
        self.max_tilt = 0.
        self.max_tracks = 0
        self.fused_total = 0
        self.frames = 0
        self.robot_trail = []

    def _init_pipelines(self):
        if self.module == 'fusion':
            self.fusion_pipeline = FusionPipeline(scenario_profile=self.layout.get('scenario_profile'))
            self.modeling_pipeline = None
            self.tracker = None
            # Inert zero-state placeholders for uniform telemetry schema (never updated in fusion env).
            self.mapping = OccupancyMap(self.cfg['mapping'])
            self.history = SceneHistory(self.mapping.grid.shape, bounds=self.mapping.bounds, resolution=self.mapping.resolution)
        elif self.module == 'mapping':
            self.fusion_pipeline = None
            self.modeling_pipeline = ModelingPipeline(self.layout, self.cfg['mapping'])
            self.tracker = self.modeling_pipeline.tracker
            self.mapping = self.modeling_pipeline.mapping
            self.history = self.modeling_pipeline.history
        else:
            self.fusion_pipeline = FusionPipeline(scenario_profile=self.layout.get('scenario_profile'))
            self.modeling_pipeline = ModelingPipeline(self.layout, self.cfg['mapping'])
            self.tracker = self.modeling_pipeline.tracker
            self.mapping = self.modeling_pipeline.mapping
            self.history = self.modeling_pipeline.history

    def configure_fusion(self, payload):
        if self.fusion_pipeline is None:
            raise PermissionError('Fusion configuration is only available in the fusion environment')
        return self.fusion_pipeline.configure(payload)

    def trigger_movable_shift(self):
        if self.module == 'fusion':
            raise PermissionError('Obstacle relocation belongs to the modeling environment')
        if not self.movable_obstacles:
            return dict(shifted=False, shift_steps=self.movable_shift, count=0)
        self.movable_shift += 1
        return dict(shifted=True, shift_steps=self.movable_shift, count=len(self.movable_obstacles))

    def current_movable_runtime(self, t):
        result = []
        for obs in self.movable_obstacles:
            pos, yaw, idx, st = movable_pose(obs, t, self.movable_shift)
            prev_idx = (idx - 1) % len(obs['states'])
            prev_pos = obs['states'][prev_idx]['position_m'][:2]
            result.append(dict(
                name=obs['name'],
                label=obs.get('label', obs['name']),
                size_m=obs['size_m'],
                position_m=pos.tolist(),
                yaw_deg=math.degrees(yaw),
                active_state_index=idx,
                states_count=len(obs['states']),
                active_zone=st.get('zone', f'位置 {idx + 1}'),
                previous_xy=list(prev_pos),
            ))
        return result

    def _update_actors(self):
        for spec, mid in zip(self.actors, self.mocap_ids):
            p, yaw = actor_pose(spec, self.data.time)
            self.data.mocap_pos[mid] = p
            self.data.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        for obs, mid in zip(self.movable_obstacles, self.movable_mocap_ids):
            p, yaw, _, _ = movable_pose(obs, self.data.time, self.movable_shift)
            self.data.mocap_pos[mid] = [p[0], p[1], 0.0]
            self.data.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def physics(self, seconds):
        steps = round(seconds / self.model.opt.timestep)
        for _ in range(steps):
            self._update_actors()
            q = self.data.qpos[3:7]
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2]**2 + q[3]**2))
            command = self.route.command(self.data.qpos, yaw) if self.data.time > 1 else np.zeros(3)
            self.control.step(command)
            self.separation.check(self.data.qpos[:2], self.data.mocap_pos[self.mocap_ids])
            height = float(self.data.qpos[2])
            tilt = math.acos(np.clip(1 - 2 * (q[1]**2 + q[2]**2), -1, 1))
            self.min_height = min(self.min_height, height)
            self.max_tilt = max(self.max_tilt, tilt)
            if height < .13 or tilt > 1.1 or not np.isfinite(self.data.qpos).all():
                raise RuntimeError(f'Go2 fell at t={self.data.time:.2f}, height={height:.3f}, tilt={tilt:.3f}; simulation stopped')
        mujoco.mj_forward(self.model, self.data)
        self.distance += float(np.linalg.norm(self.data.qpos[:2] - self.previous_xy))
        self.previous_xy = self.data.qpos[:2].copy()

    def tick(self):
        dt = 1 / self.cfg['simulation']['sensor_hz']
        self.physics(dt)
        frame = self.sensors.capture(self.model, self.data)
        return self.process_frame(frame, self.sensors.overview_image(self.data))

    def process_frame(self, frame, overview, truth_override=None):
        dt = max(.001, frame.time - self.last_frame_time) if hasattr(self, 'last_frame_time') else 1 / self.cfg['simulation']['sensor_hz']
        self.last_frame_time = frame.time
        truth = truth_override if truth_override is not None else [
            dict(name=s['name'], kind=s['kind'], position=actor_pose(s, frame.time)[0].tolist())
            for s in self.actors
        ]
        movable_runtime = self.current_movable_runtime(frame.time)
        fusion_eval = None
        modeling_eval = None
        changes = None

        if self.module == 'fusion':
            active_frame, detections, tracks, fusion_eval, images = self.fusion_pipeline.process(frame, overview, truth)
            images['map'] = self.mapping.image()
        elif self.module == 'mapping':
            active_frame = frame
            detections, tracks, changes, modeling_eval, images = self.modeling_pipeline.process(
                frame, overview, self.data.qpos[:2], dt, movable_runtime=movable_runtime
            )
        else:
            active_frame, detections, _, fusion_eval, f_imgs = self.fusion_pipeline.process(frame, overview, truth)
            tracks = self.modeling_pipeline.tracker.update(detections, active_frame.time)
            self.modeling_pipeline.dual_mapper.update(active_frame.points, active_frame.lidar_origin, tracks, dt)
            modeling_eval, ghost_mask = self.modeling_pipeline.evaluator.evaluate(
                self.modeling_pipeline.dual_mapper, tracks, movable_runtime, None
            )
            changes = self.history.update(self.mapping.occupancy(), tracks, active_frame.time, modeling_eval['movable_obstacles'])
            modeling_eval['layer_overlays']['added_cells_xy'] = changes.get('highlight_added_xy', [])
            modeling_eval['layer_overlays']['cleared_cells_xy'] = changes.get('highlight_cleared_xy', [])
            images = dict(
                f_imgs,
                map=self.mapping.image(),
                ghost_compare=self.modeling_pipeline.dual_mapper.render_ghost_comparison(
                    ghost_mask, tracks, self.data.qpos[:2], modeling_eval['ghost_suppression_rate_pct']
                ),
            )

        self.frames += 1
        fused_count = sum(d.source in ('rgbd+lidar', 'depth+lidar', 'rgb+lidar') for d in detections)
        self.fused_total += fused_count
        self.max_tracks = max(self.max_tracks, sum(tr['observed'] for tr in tracks))
        q = self.data.qpos[3:7]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2]**2 + q[3]**2))
        self.robot_trail.append(self.data.qpos[:2].tolist())
        self.robot_trail = self.robot_trail[-1000:]
        scenario_zones = self.layout.get('scenario_profile', {}).get('scenario_zones', [])
        rx, ry = float(self.data.qpos[0]), float(self.data.qpos[1])
        active_zone = None
        for z in scenario_zones:
            b = z['bounds_m']
            if b[0] <= rx <= b[1] and b[2] <= ry <= b[3]:
                active_zone = dict(id=z['id'], index=z.get('index', 1), name=z.get('name', z['id']),
                                   short_name=z.get('short_name', z.get('name', z['id'])), focus=z.get('focus', ''))
                self.visited_zones.add(z['id'])
                break
        zone_progress = [
            dict(id=z['id'], index=z.get('index', i + 1), name=z.get('name', z['id']),
                 short_name=z.get('short_name', z.get('name', z['id'])),
                 active=bool(active_zone and active_zone['id'] == z['id']),
                 visited=z['id'] in self.visited_zones)
            for i, z in enumerate(scenario_zones)
        ]
        observations = [
            dict(
                kind=d.kind,
                bbox=d.display_bbox or d.bbox,
                measurement_bbox=d.bbox,
                bbox_basis=('human_extent_estimate' if d.kind == 'person' else 'cart_extent_estimate')
                if d.display_bbox else 'observed_detection',
                position=d.position.tolist() if d.position is not None else None,
                camera_position=d.camera_position.tolist() if d.camera_position is not None else None,
                lidar_position=d.lidar_position.tolist() if d.lidar_position is not None else None,
                rgb_mono_position=d.rgb_mono_position.tolist() if d.rgb_mono_position is not None else None,
                source=d.source,
                lidar_points=d.lidar_count,
                track_id=d.track_id,
            )
            for d in detections
        ]
        state = dict(
            scene=self.scene,
            scene_name=self.layout['name'],
            scenario_profile=self.layout.get('scenario_profile', {}),
            active_zone=active_zone,
            zone_progress=zone_progress,
            module=self.module,
            time=active_frame.time,
            environment=self.environment,
            scene_layout=scene_summary(self.layout),
            robot=dict(
                position=self.data.qpos[:3].tolist(),
                quaternion=q.tolist(),
                yaw=yaw,
                distance=self.distance,
                trail=self.robot_trail.copy(),
                route=self.route.points.tolist(),
                waypoint=self.route.index,
                laps=self.route.laps,
            ),
            tracks=tracks,
            observations=observations,
            detections=len(detections),
            fused=fused_count,
            point_count=len(active_frame.points),
            actor_count=len(self.actors),
            changes=changes,
            fusion_eval=fusion_eval,
            modeling_eval=modeling_eval,
            movable_obstacles=movable_runtime,
            map=dict(bounds=self.mapping.bounds, resolution=self.mapping.resolution, observed_cells=int(self.mapping.observed.sum())),
            evaluation_truth=truth,
            sensor=dict(width=active_frame.rgb.shape[1], height=active_frame.rgb.shape[0], hz=self.cfg['simulation']['sensor_hz']),
            point_preview=active_frame.points[::max(1, len(active_frame.points) // 1800)].round(3).tolist() if len(active_frame.points) else [],
            metrics=self.metrics(),
        )
        state['separation'] = self.separation.status()
        return active_frame, state, images

    def metrics(self):
        return dict(
            frames=self.frames,
            distance_m=round(self.distance, 3),
            min_base_height_m=round(self.min_height, 3) if math.isfinite(self.min_height) else None,
            max_tilt_deg=round(math.degrees(self.max_tilt), 2),
            max_observed_tracks=self.max_tracks,
            fused_detections=self.fused_total,
        )

    def close(self):
        if self.sensors:
            self.sensors.close()
