"""Controlled sensor degradation injection for complex-environment fusion verification."""
from dataclasses import dataclass, replace
import numpy as np

PERCEPTION_MODES = ('fusion', 'rgb_only', 'depth_only', 'lidar_only')
DEGRADATION_KEYS = ('low_light', 'depth_noise', 'lidar_sparse')

MODE_LABELS = {
    'fusion': '多源融合 (RGB-D+LiDAR)',
    'rgb_only': '仅可见光 (RGB)',
    'depth_only': '仅深度 (Depth)',
    'lidar_only': '仅激光雷达 (LiDAR)',
}

DEGRADATION_LABELS = {
    'low_light': '低光照/暗光退化',
    'depth_noise': '深度噪声/缺失',
    'lidar_sparse': '雷达稀疏/抖动',
}


@dataclass
class DegradationConfig:
    perception_mode: str = 'fusion'
    low_light: bool = False
    depth_noise: bool = False
    lidar_sparse: bool = False

    def as_dict(self):
        active = [k for k in DEGRADATION_KEYS if getattr(self, k)]
        return dict(
            perception_mode=self.perception_mode,
            perception_mode_label=MODE_LABELS[self.perception_mode],
            degradations=dict(
                low_light=self.low_light,
                depth_noise=self.depth_noise,
                lidar_sparse=self.lidar_sparse,
            ),
            active_degradations=active,
            active_labels=[DEGRADATION_LABELS[k] for k in active],
        )


class DegradationInjector:
    """Applies reproducible, non-destructive complex-environment sensor degradations."""

    def __init__(self, initial=None, scenario_profile=None):
        self.config = DegradationConfig()
        self.light_zones = (scenario_profile or {}).get('light_zones', [])
        if initial:
            self.update(initial)

    def update(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Invalid fusion configuration payload')
        candidate = replace(self.config)
        if 'perception_mode' in payload:
            mode = payload['perception_mode']
            if mode not in PERCEPTION_MODES:
                raise ValueError(f'Unknown perception_mode: {mode}')
            candidate.perception_mode = mode
        degs = payload.get('degradations', payload)
        if not isinstance(degs, dict):
            raise ValueError('degradations must be an object')
        for key in DEGRADATION_KEYS:
            if key in degs:
                if not isinstance(degs[key], bool):
                    raise ValueError(f'{key} must be a boolean')
                setattr(candidate, key, degs[key])
        self.config = candidate
        return self.config.as_dict()

    def apply(self, frame):
        cfg = self.config
        x, y = frame.camera_origin[:2]
        zone = next((z for z in self.light_zones if z['bounds_m'][0] <= x <= z['bounds_m'][1]
                     and z['bounds_m'][2] <= y <= z['bounds_m'][3]), None)
        cfg_dict = cfg.as_dict()
        cfg_dict['active_light_zone'] = zone['label'] if zone else None
        if zone:
            cfg_dict['degradations']['low_light'] = True
            if 'low_light' not in cfg_dict['active_degradations']:
                cfg_dict['active_degradations'].append('low_light')
                cfg_dict['active_labels'].append(DEGRADATION_LABELS['low_light'])
        if not (cfg.low_light or zone or cfg.depth_noise or cfg.lidar_sparse):
            return frame, cfg_dict
        seed = int(round(frame.time * 1000.0)) & 0x7FFFFFFF
        rng = np.random.default_rng(seed + 137)
        rgb = frame.rgb
        depth = frame.depth
        points = frame.points

        if cfg.low_light or zone:
            # Simulate dim exposure: strong luminance drop, desaturated shadow crush + ISO noise.
            f_rgb = rgb.astype(np.float32) / 255.0
            gray = f_rgb.mean(axis=2, keepdims=True)
            desat = f_rgb * 0.42 + gray * 0.58
            brightness = 0.20 if cfg.low_light else float(zone['brightness'])
            dim = np.power(np.clip(desat, 0.0, 1.0), 1.45) * brightness * 255.0
            noise = rng.normal(0.0, 11.5, dim.shape).astype(np.float32)
            rgb = np.clip(dim + noise, 0.0, 255.0).astype(np.uint8)

        if cfg.depth_noise:
            # Simulate stereo failure holes (35% dropout) and elevated metric depth variance.
            depth = depth.copy()
            valid = depth > 0.15
            if np.any(valid):
                noise = rng.normal(0.0, 0.30, depth.shape).astype(np.float32)
                depth[valid] = np.clip(depth[valid] + noise[valid], 0.16, 20.0)
                dropout = rng.random(depth.shape) < 0.35
                # Add vertical stereo-mismatch strip dropouts for visual clarity.
                h, w = depth.shape
                for _ in range(6):
                    x0 = int(rng.integers(0, max(1, w - 24)))
                    y0 = int(rng.integers(0, max(1, h - 24)))
                    dropout[y0:y0 + 18, x0:x0 + 22] = True
                depth[valid & dropout] = 0.0

        if cfg.lidar_sparse and len(points):
            # Subsample 68% of returns and inject 8cm 3D range jitter.
            keep = rng.random(len(points)) < 0.32
            if not np.any(keep):
                keep[0] = True
            pts = points[keep].copy()
            pts += rng.normal(0.0, 0.085, pts.shape)
            points = pts

        degraded = replace(frame, rgb=rgb, depth=depth, points=points)
        return degraded, cfg_dict
