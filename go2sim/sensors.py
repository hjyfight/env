"""Rendered RGB-D and geometric ray-cast lidar, with no target labels in outputs."""
from dataclasses import dataclass, field
import numpy as np
import mujoco
from .world import rotation

@dataclass
class SensorFrame:
    time: float
    rgb: np.ndarray
    depth: np.ndarray
    points: np.ndarray  # world XYZ; unlabelled measurements
    lidar_origin: np.ndarray
    lidar_rotation: np.ndarray
    camera_origin: np.ndarray
    camera_rotation: np.ndarray  # optical to world: right, down, forward
    K: np.ndarray
    timestamps: dict = field(default_factory=dict)
    raw_depth: np.ndarray | None = None
    raw_depth_K: np.ndarray | None = None
    lidar_base_pose: np.ndarray | None = None

def project(points, origin, optical_rotation, K):
    p = (points - origin) @ optical_rotation
    z = p[:, 2]
    uv = p[:, :2] / np.maximum(z[:, None], 1e-8)
    uv = uv * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z

def unproject(uv, z, origin, optical_rotation, K):
    xy = (uv - [K[0, 2], K[1, 2]]) / [K[0, 0], K[1, 1]]
    p = np.column_stack([xy * z[:, None], z])
    return p @ optical_rotation.T + origin

class Sensors:
    def __init__(self, model, cfg):
        self.cfg = cfg
        c, l = cfg['camera'], cfg['lidar']
        self.rng = np.random.default_rng(cfg['simulation']['seed'])
        self.renderer = mujoco.Renderer(model, height=c['height'], width=c['width'])
        self.overview = mujoco.Renderer(model, height=540, width=960)
        self.camera_id = model.camera('d435i').id
        self.base_id = model.body('base').id
        f = c['height'] / (2*np.tan(np.deg2rad(c['vertical_fov_deg'])/2))
        self.K = np.array([[f, 0, (c['width']-1)/2], [0, f, (c['height']-1)/2], [0, 0, 1.]])
        az = np.linspace(-np.pi, np.pi, l['horizontal_samples'], endpoint=False)
        el = np.deg2rad(np.linspace(*l['vertical_fov_deg'], l['vertical_samples']))
        az, el = np.meshgrid(az, el)
        self.directions = np.column_stack([(np.cos(el)*np.cos(az)).ravel(), (np.cos(el)*np.sin(az)).ravel(), np.sin(el).ravel()])
        self.lidar_rotation = rotation(l['rpy_deg'])
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = [0, 0, .3]
        self.view.distance = 18
        self.view.azimuth = 118
        self.view.elevation = -62
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0  # Hide robot collision shapes in RGB.

    def capture(self, model, data):
        c, l = self.cfg['camera'], self.cfg['lidar']
        self.renderer.update_scene(data, camera='d435i', scene_option=self.option)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        valid = (depth >= c['near']) & (depth <= c['far'])
        depth += self.rng.normal(0, c['depth_noise_std'], depth.shape).astype(np.float32)
        depth[~valid] = 0
        base_R = data.xmat[self.base_id].reshape(3, 3)
        origin = data.xpos[self.base_id] + base_R @ np.array(l['position'])
        lidar_R = base_R @ self.lidar_rotation
        rays = np.ascontiguousarray(self.directions @ lidar_R.T)
        distances = np.full(len(rays), -1., dtype=np.float64)
        ids = np.full(len(rays), -1, dtype=np.int32)
        mujoco.mj_multiRay(model, data, origin, rays.ravel(), np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), 1, -1, ids, distances, len(rays), l['max_range'])
        mask = (distances >= l['min_range']) & (distances <= l['max_range'])
        distances = distances[mask] + self.rng.normal(0, l['noise_std'], mask.sum())
        points = origin + rays[mask] * distances[:, None]
        # Renderer camera rotation -> ROS optical convention.
        optical_R = data.cam_xmat[self.camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
        return SensorFrame(float(data.time), rgb, depth, points, origin.copy(), lidar_R, data.cam_xpos[self.camera_id].copy(), optical_R, self.K)

    def overview_image(self, data):
        self.overview.update_scene(data, camera=self.view, scene_option=self.option)
        return self.overview.render().copy()

    def close(self):
        self.renderer.close(); self.overview.close()
