"""RGB-only baseline detection, depth/lidar association and Kalman tracking.

No simulator target names, geometry IDs, true actor poses or prescribed routes
are accepted by this module. Colours encode class only, never target identity.
"""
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

def detect_rgb(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    detections = []
    for kind, lower, upper in [('person', (96, 90, 45), (127, 255, 255)), ('cart', (0, 135, 60), (22, 255, 255))]:
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for label in range(1, n):
            x, y, w, h, area = stats[label]
            if area < 24 or h < 7 or w < 3:
                continue
            detections.append(Detection(kind, [int(x), int(y), int(w), int(h)], labels == label))
    return detections

def fuse(frame, detections):
    uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K)
    pixels = np.clip(np.rint(uv), -100000, 100000).astype(int)
    height, width = frame.depth.shape
    valid = (z > .15) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    for det in detections:
        ys, xs = np.where(det.mask & (frame.depth > .15))
        if len(xs) < 6:
            continue
        depths = frame.depth[ys, xs]
        median = float(np.median(depths))
        keep = abs(depths - median) < max(.20, median*.035)
        camera_points = unproject(np.column_stack([xs[keep], ys[keep]]), depths[keep], frame.camera_origin, frame.camera_rotation, frame.K)
        if not len(camera_points):
            continue
        camera_position = np.median(camera_points, axis=0)
        indices = np.flatnonzero(valid)
        indices = indices[det.mask[pixels[indices, 1], pixels[indices, 0]]]
        indices = indices[abs(z[indices] - median) < max(.3, median*.04)]
        det.lidar_count = len(indices)
        if len(indices) >= 2:
            lidar_position = np.median(frame.points[indices], axis=0)
            # Approximate variances include surface sampling uncertainty.
            camera_var = (.035 + .006*median**2)**2
            lidar_var = (.045 + .012*median)**2
            det.position = (camera_position / camera_var + lidar_position / lidar_var) / (1/camera_var + 1/lidar_var)
            det.source = 'rgbd+lidar'
        else:
            det.position = camera_position
            det.source = 'rgbd'
    return merge_fragments(detections)

def merge_fragments(detections):
    """Merge occluded colour components by measured 3-D proximity, without truth."""
    result=[]
    remaining=list(detections)
    while remaining:
        anchor=remaining.pop(0)
        if anchor.position is None:
            result.append(anchor)
            continue
        group=[anchor]
        changed=True
        while changed:
            changed=False
            for other in remaining[:]:
                if other.kind!=anchor.kind or other.position is None:
                    continue
                gate=.7 if anchor.kind=='cart' else .45
                if any(np.linalg.norm(other.position[:2]-item.position[:2])<gate for item in group):
                    remaining=[d for d in remaining if d is not other]
                    group.append(other);changed=True
        if len(group)>1:
            mask=np.logical_or.reduce([d.mask for d in group])
            yy,xx=np.where(mask)
            # Prefer measurements supported by lidar when a partial component has
            # depth only; colour masks and lidar counts retain the union.
            supported=[d for d in group if d.source=='rgbd+lidar'] or group
            weights=[max(1,d.mask.sum()) for d in supported]
            position=np.average([d.position for d in supported],axis=0,weights=weights)
            anchor=Detection(anchor.kind,[int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)],mask,position,sum(d.lidar_count for d in group),'rgbd+lidar' if any(d.source=='rgbd+lidar' for d in group) else 'rgbd')
            scores=[d.confidence for d in group if d.confidence is not None]
            if scores:anchor.confidence=max(scores)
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
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        G = np.array([[dt*dt/2, 0], [0, dt*dt/2], [dt, 0], [0, dt]])
        for tr in self.tracks:
            tr.x = F @ tr.x; tr.P = F @ tr.P @ F.T + G @ G.T * .8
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
                R = np.eye(2) * (.10 if det.source == 'rgbd+lidar' else .20)**2
                S = H @ tr.P @ H.T + R
                K = np.linalg.solve(S, H @ tr.P).T
                tr.x += K @ (det.position[:2] - H @ tr.x)
                I = np.eye(4) - K @ H
                tr.P = I @ tr.P @ I.T + K @ R @ K.T
                tr.last_seen = t; tr.hits += 1; tr.source = det.source; tr.lidar_count = det.lidar_count
                det.track_id = tr.id; matched.add(j)
        for j, det in enumerate(localized):
            if j in matched:
                continue
            tr = Track(self.next_id, det.kind, np.r_[det.position[:2], 0., 0.], np.diag([.1, .1, 1., 1.]), t, source=det.source, lidar_count=det.lidar_count)
            self.next_id += 1; self.tracks.append(tr); det.track_id = tr.id
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= 2.0]
        for tr in self.tracks:
            tr.history.append(tr.x[:2].tolist()); tr.history = tr.history[-100:]
        return self.snapshot(t)

    def snapshot(self, t):
        return [dict(id=tr.id, kind=tr.kind, position=tr.x[:2].tolist(), velocity=tr.x[2:].tolist(), observed=t-tr.last_seen < .15, age=round(t-tr.last_seen, 3), source=tr.source, lidar_points=tr.lidar_count, history=tr.history.copy()) for tr in self.tracks if tr.hits >= 2]

def annotate(frame, detections):
    rgb = frame.rgb.copy()
    uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K)
    h, w = rgb.shape[:2]
    valid = (z > .1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    for u, v in uv[valid][::3].astype(int):
        cv2.circle(rgb, (u, v), 1, (60, 235, 187), -1)
    for d in detections:
        x, y, w, h = d.bbox
        color = (75, 176, 255) if d.kind == 'person' else (255, 159, 68)
        cv2.rectangle(rgb, (x, y), (x+w, y+h), color, 2)
        label = f'{d.kind} #{d.track_id or "?"} L:{d.lidar_count}'
        if d.confidence is not None:
            label=f'{d.kind} {d.confidence:.0%}'
            if d.position is not None:label+=f' {np.linalg.norm(d.position):.1f}m'
        cv2.putText(rgb, label, (x, max(14, y-5)), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
    return rgb
