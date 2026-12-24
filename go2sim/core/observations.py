"""Shared sensor-derived detections, coordinate estimates and tracking; no simulator truth input."""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from .sensors import project, unproject


@dataclass
class Detection:
    kind: str
    bbox: list
    mask: np.ndarray
    position: np.ndarray | None = None
    lidar_count: int = 0
    source: str = 'unlocalized'
    track_id: int | None = None
    confidence: float | None = None
    rgb_mono_position: np.ndarray | None = None
    camera_position: np.ndarray | None = None
    lidar_position: np.ndarray | None = None
    display_bbox: list | None = None


def _estimate_rgb_mono(kind, bbox, frame):
    """Estimate coarse 3-D target position from RGB bbox height and camera intrinsics only."""
    x, y, w, h = bbox
    if h < 6 or frame.K[1, 1] <= 0:
        return None
    # Physical prior height of the segmented visual region (person blue torso ~0.68m, cart orange load ~0.60m).
    prior_h = 0.68 if kind == 'person' else 0.58
    z_est = float(np.clip(frame.K[1, 1] * prior_h / float(h), 0.5, 18.0))
    uv = np.array([[x + w * 0.5, y + h * 0.5]], dtype=float)
    pos = unproject(uv, np.array([z_est], dtype=float), frame.camera_origin, frame.camera_rotation, frame.K)[0]
    return pos


def detect_rgb(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    detections = []
    for kind, lower, upper in [('person', (96, 90, 45), (127, 255, 255)), ('cart', (0, 135, 60), (22, 255, 255))]:
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        if float(rgb.mean()) < 48:
            # Remove exposure-noise speckles while preserving narrow distant objects in normal light.
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for label in range(1, n):
            x, y, w, h, area = stats[label]
            if area < 24 or h < 7 or w < 3:
                continue
            detections.append(Detection(kind, [int(x), int(y), int(w), int(h)], labels == label))
    return detections


def _cluster_3d_foreground(points, frame, source_tag):
    """Pure geometric 3-D foreground clustering (no colour, no ground truth).

    Separates compact human/cart-sized clusters from elongated walls/structures
    and projects clusters that lie inside the camera FOV for visual overlay.
    """
    if len(points) < 6:
        return []
    fg = points[(points[:, 2] > 0.22) & (points[:, 2] < 1.82)]
    if len(fg) < 6:
        return []
    # Restrict to 14m radius around sensor for tractable grid clustering.
    rel = fg[:, :2] - frame.lidar_origin[:2]
    dist = np.linalg.norm(rel, axis=1)
    fg = fg[(dist > 0.55) & (dist < 14.5)]
    if len(fg) < 6:
        return []
    res = 0.16
    xy_min = fg[:, :2].min(axis=0) - res
    xy_max = fg[:, :2].max(axis=0) + res
    cols = int(np.ceil((xy_max[0] - xy_min[0]) / res)) + 1
    rows = int(np.ceil((xy_max[1] - xy_min[1]) / res)) + 1
    if cols <= 1 or rows <= 1 or cols * rows > 120000:
        return []
    grid_xy = np.floor((fg[:, :2] - xy_min) / res).astype(int)
    occ = np.zeros((rows, cols), np.uint8)
    occ[grid_xy[:, 1], grid_xy[:, 0]] = 1
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8), iterations=1)
    num, labels = cv2.connectedComponents(occ)
    pt_labels = labels[grid_xy[:, 1], grid_xy[:, 0]]
    h_img, w_img = frame.depth.shape
    uv_all, z_all = project(fg, frame.camera_origin, frame.camera_rotation, frame.K)
    high_points = points[(points[:, 2] > 1.94) & (points[:, 2] < 2.48)]
    canopy_points = points[(points[:, 2] > 1.94) & (points[:, 2] < 2.52)]
    detections = []
    for cid in range(1, num):
        idx = np.flatnonzero(pt_labels == cid)
        if len(idx) < 5:
            continue
        cluster = fg[idx]
        # Reject tall structures (walls, columns, tree trunks) extending above human head height.
        if len(high_points):
            lower = cluster[:, :2].min(axis=0) - .18
            upper = cluster[:, :2].max(axis=0) + .18
            if np.count_nonzero(np.all((high_points[:, :2] >= lower) & (high_points[:, :2] <= upper), axis=1)) >= 2:
                continue
        # Reject tree trunks under overhanging canopies (canopy front face sits ~0.3-0.9m ahead of trunk).
        if len(canopy_points):
            center_xy = np.median(cluster[:, :2], axis=0)
            if np.count_nonzero(np.linalg.norm(canopy_points[:, :2] - center_xy, axis=1) <= 0.95) >= 4:
                continue
        span_xy = cluster[:, :2].max(axis=0) - cluster[:, :2].min(axis=0)
        max_xy = float(max(span_xy[0], span_xy[1]))
        z_max = float(cluster[:, 2].max())
        z_min = float(cluster[:, 2].min())
        # Reject elongated walls, large furniture banks, and flat floor/low curbs.
        if max_xy > 1.35 or max_xy < 0.10 or z_max < 0.50 or (z_max - z_min) < 0.18:
            continue
        # Classify purely from 3-D geometric proportions: tall narrow -> person, lower/wider -> cart.
        kind = 'person' if (z_max >= 1.4 and max_xy <= 0.65) else 'cart'
        if kind == 'cart' and (z_max > 1.22 or max_xy < 0.30):
            continue
        centroid = np.median(cluster, axis=0)
        c_uv = uv_all[idx]
        c_z = z_all[idx]
        in_fov = (c_z > 0.25) & (c_uv[:, 0] >= 0) & (c_uv[:, 0] < w_img) & (c_uv[:, 1] >= 0) & (c_uv[:, 1] < h_img)
        if np.count_nonzero(in_fov) < 3:
            continue
        u_vals = c_uv[in_fov, 0]
        v_vals = c_uv[in_fov, 1]
        pad = 6
        x0 = max(0, int(np.floor(u_vals.min())) - pad)
        y0 = max(0, int(np.floor(v_vals.min())) - pad)
        x1 = min(w_img - 1, int(np.ceil(u_vals.max())) + pad)
        y1 = min(h_img - 1, int(np.ceil(v_vals.max())) + pad)
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        mask = np.zeros((h_img, w_img), dtype=bool)
        mask[y0:y1 + 1, x0:x1 + 1] = True
        det = Detection(
            kind=kind,
            bbox=[x0, y0, x1 - x0 + 1, y1 - y0 + 1],
            mask=mask,
            position=centroid,
            lidar_count=len(idx) if source_tag == 'lidar_only' else 0,
            source=source_tag,
            camera_position=centroid if source_tag == 'depth_only' else None,
            lidar_position=centroid if source_tag == 'lidar_only' else None,
        )
        detections.append(det)
    return detections


def detect_lidar_clusters(frame):
    """Detect foreground targets strictly from 3-D LiDAR points."""
    return _cluster_3d_foreground(frame.points, frame, 'lidar_only')


def detect_depth_clusters(frame):
    """Detect foreground targets strictly from aligned metric depth."""
    h, w = frame.depth.shape
    step = 4
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    depths = frame.depth[ys, xs]
    valid = (depths > 0.45) & (depths < 14.0)
    if np.count_nonzero(valid) < 16:
        return []
    uv = np.column_stack([xs[valid], ys[valid]]).astype(float)
    pts = unproject(uv, depths[valid].astype(float), frame.camera_origin, frame.camera_rotation, frame.K)
    return _cluster_3d_foreground(pts, frame, 'depth_only')


def fuse(frame, detections):
    uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K) if len(frame.points) else (np.empty((0, 2)), np.empty((0,)))
    pixels = np.clip(np.rint(uv), -100000, 100000).astype(int) if len(uv) else np.empty((0, 2), dtype=int)
    height, width = frame.depth.shape
    valid = (z > .15) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height) if len(z) else np.zeros(0, dtype=bool)
    for det in detections:
        det.rgb_mono_position = _estimate_rgb_mono(det.kind, det.bbox, frame)
        ys, xs = np.where(det.mask & (frame.depth > .15))
        camera_position = None
        median = None
        depth_spread = 0.0
        if len(xs) >= 6:
            depths = frame.depth[ys, xs]
            median = float(np.median(depths))
            depth_spread = float(np.median(np.abs(depths - median)))
            keep = abs(depths - median) < max(.20, median * .035, depth_spread * 1.8)
            camera_points = unproject(np.column_stack([xs[keep], ys[keep]]), depths[keep], frame.camera_origin, frame.camera_rotation, frame.K)
            if len(camera_points):
                camera_position = np.median(camera_points, axis=0)
                det.camera_position = camera_position
        indices = np.flatnonzero(valid)
        if len(indices):
            indices = indices[det.mask[pixels[indices, 1], pixels[indices, 0]]]
            if median is not None and len(indices):
                indices = indices[abs(z[indices] - median) < max(.35, median * .05, depth_spread * 2.5)]
            elif len(indices):
                z_med = float(np.median(z[indices]))
                indices = indices[abs(z[indices] - z_med) < max(.45, z_med * .08)]
        det.lidar_count = len(indices)
        if len(indices) >= 2:
            lidar_position = np.median(frame.points[indices], axis=0)
            det.lidar_position = lidar_position
            if camera_position is not None:
                # Adaptive variance incorporates observed depth scatter so noisy depth defers cleanly to LiDAR.
                camera_var = (.035 + .006 * median**2 + 1.6 * max(0.0, depth_spread - 0.025))**2
                lidar_var = (.045 + .012 * median)**2
                det.position = (camera_position / camera_var + lidar_position / lidar_var) / (1 / camera_var + 1 / lidar_var)
                det.source = 'rgbd+lidar'
            else:
                det.position = lidar_position
                det.source = 'rgb+lidar'
        elif camera_position is not None:
            det.position = camera_position
            det.source = 'rgbd'
    return merge_fragments(detections)


def merge_fragments(detections):
    """Merge occluded colour components by measured 3-D proximity, without truth."""
    result = []
    remaining = list(detections)
    while remaining:
        anchor = remaining.pop(0)
        if anchor.position is None:
            result.append(anchor)
            continue
        group = [anchor]
        changed = True
        while changed:
            changed = False
            for other in remaining[:]:
                if other.kind != anchor.kind or other.position is None:
                    continue
                gate = .7 if anchor.kind == 'cart' else .45
                if any(np.linalg.norm(other.position[:2] - item.position[:2]) < gate for item in group):
                    remaining = [d for d in remaining if d is not other]
                    group.append(other)
                    changed = True
        if len(group) > 1:
            mask = np.logical_or.reduce([d.mask for d in group])
            yy, xx = np.where(mask)
            multi = [d for d in group if d.source in ('rgbd+lidar', 'depth+lidar', 'rgb+lidar')]
            supported = multi or group
            weights = [max(1, int(d.mask.sum())) for d in supported]
            position = np.average([d.position for d in supported], axis=0, weights=weights)
            cam_items = [d for d in group if d.camera_position is not None]
            lid_items = [d for d in group if d.lidar_position is not None]
            mono_items = [d for d in group if d.rgb_mono_position is not None]
            source = multi[0].source if multi else anchor.source
            merged = Detection(
                anchor.kind,
                [int(xx.min()), int(yy.min()), int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)],
                mask,
                position,
                sum(d.lidar_count for d in group),
                source,
                rgb_mono_position=np.mean([d.rgb_mono_position for d in mono_items], axis=0) if mono_items else None,
                camera_position=np.mean([d.camera_position for d in cam_items], axis=0) if cam_items else None,
                lidar_position=np.mean([d.lidar_position for d in lid_items], axis=0) if lid_items else None,
            )
            scores = [d.confidence for d in group if d.confidence is not None]
            if scores:
                merged.confidence = max(scores)
            anchor = merged
        result.append(anchor)
    return result


@dataclass
class Track:
    id: int
    kind: str
    x: np.ndarray
    P: np.ndarray
    last_seen: float
    hits: int = 1
    source: str = ''
    lidar_count: int = 0
    history: list = field(default_factory=list)


class Tracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.last_time = None

    def update(self, detections, t):
        dt = max(.001, t - self.last_time) if self.last_time is not None else .1
        self.last_time = t
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        for tr in self.tracks:
            tr.x = F @ tr.x
            tr.P = F @ tr.P @ F.T + G @ G.T * .8
        localized = [d for d in detections if d.position is not None]
        matched = set()
        if self.tracks and localized:
            cost = np.array([[np.linalg.norm(tr.x[:2] - d.position[:2]) if tr.kind == d.kind else 1e6 for d in localized] for tr in self.tracks])
            rows, cols = linear_sum_assignment(cost)
            H = np.eye(2, 4)
            for i, j in zip(rows, cols):
                if cost[i, j] > 1.15:
                    continue
                tr, det = self.tracks[i], localized[j]
                is_multi = det.source in ('rgbd+lidar', 'depth+lidar', 'rgb+lidar')
                R = np.eye(2) * (.10 if is_multi else .22)**2
                S = H @ tr.P @ H.T + R
                K = np.linalg.solve(S, H @ tr.P).T
                tr.x += K @ (det.position[:2] - H @ tr.x)
                I = np.eye(4) - K @ H
                tr.P = I @ tr.P @ I.T + K @ R @ K.T
                tr.last_seen = t
                tr.hits += 1
                tr.source = det.source
                tr.lidar_count = det.lidar_count
                det.track_id = tr.id
                matched.add(j)
        for j, det in enumerate(localized):
            if j in matched:
                continue
            tr = Track(self.next_id, det.kind, np.r_[det.position[:2], 0., 0.], np.diag([.1, .1, 1., 1.]), t, source=det.source, lidar_count=det.lidar_count)
            self.next_id += 1
            self.tracks.append(tr)
            det.track_id = tr.id
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= 2.0]
        for tr in self.tracks:
            tr.history.append(tr.x[:2].tolist())
            tr.history = tr.history[-100:]
        return self.snapshot(t)

    def snapshot(self, t):
        return [
            dict(
                id=tr.id,
                kind=tr.kind,
                position=tr.x[:2].tolist(),
                velocity=tr.x[2:].tolist(),
                observed=t - tr.last_seen < .15,
                age=round(t - tr.last_seen, 3),
                source=tr.source,
                lidar_points=tr.lidar_count,
                history=tr.history.copy(),
            )
            for tr in self.tracks if tr.hits >= 2
        ]


