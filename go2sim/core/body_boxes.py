"""Whole-target display extents from sensor estimates, independent of localization masks."""
import numpy as np
from .sensors import project


def target_display_box(frame, detection, mode='fusion'):
    """Cover people and carts without treating unseen pixels as measured target points.

    Simulated people stand on z=0 and are approximately 1.8 m tall. Their RGB
    class mask identifies the torso only. Carts have a .92 x .66 m deck and
    wheels below the orange load. Real learned detector boxes are kept.
    """
    if detection.kind not in ('person', 'cart') or detection.confidence is not None:
        return None
    image_h, image_w = frame.rgb.shape[:2]
    x, y, w, h = detection.bbox
    if w <= 0 or h <= 0:
        return None
    if mode == 'rgb_only' or detection.position is None:
        # RGB-only must not read depth or LiDAR; use torso/load proportions.
        if detection.kind == 'person':
            bounds = [x - max(2, w * .20), y - h * .65,
                      x + w + max(2, w * .20), y + h * 2.45]
        else:
            bounds = [x - max(2, w * .28), y - max(2, h * .12),
                      x + w + max(2, w * .28), y + h * 1.65]
    else:
        center = np.asarray(detection.position[:2], dtype=float)
        if not np.isfinite(center).all():
            return None
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        radius, height = (.34, 1.82) if detection.kind == 'person' else (.57, .96)
        ring = center + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        body = np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (0., height)])
        uv, z = project(body, frame.camera_origin, frame.camera_rotation, frame.K)
        valid = (z > .15) & np.isfinite(uv).all(axis=1)
        if not valid.any():
            return None
        # Preserve observed pixels when the measured surface centroid is offset.
        lo = np.minimum(uv[valid].min(axis=0), [x, y]) - 2
        hi = np.maximum(uv[valid].max(axis=0), [x + w, y + h]) + 2
        bounds = [*lo, *hi]
    x0 = int(np.clip(np.floor(bounds[0]), 0, image_w - 1))
    y0 = int(np.clip(np.floor(bounds[1]), 0, image_h - 1))
    x1 = int(np.clip(np.ceil(bounds[2]), 0, image_w - 1))
    y1 = int(np.clip(np.ceil(bounds[3]), 0, image_h - 1))
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1] if x1 > x0 and y1 > y0 else None


def person_display_box(frame, detection, mode='fusion'):
    return target_display_box(frame, detection, mode) if detection.kind == 'person' else None


def cart_display_box(frame, detection, mode='fusion'):
    return target_display_box(frame, detection, mode) if detection.kind == 'cart' else None


def set_target_display_boxes(frame, detections, mode='fusion'):
    for detection in detections:
        detection.display_bbox = target_display_box(frame, detection, mode)
    return detections


def set_person_display_boxes(frame, detections, mode='fusion'):
    for detection in detections:
        detection.display_bbox = person_display_box(frame, detection, mode)
    return detections
