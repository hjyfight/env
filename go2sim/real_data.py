"""ROS-independent real-data decoding, buffering, transforms and depth alignment."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def stamp_seconds(msg):
    header = getattr(msg, 'header', None)
    return header.stamp.sec + header.stamp.nanosec / 1e9 if header else None


def decode_image(msg, depth_scale=.001):
    """Respect row padding and byte order; return RGB uint8 or depth metres."""
    layouts = {'rgb8': ('u1', 3), 'bgr8': ('u1', 3), 'rgba8': ('u1', 4),
               'bgra8': ('u1', 4), 'mono8': ('u1', 1), '16UC1': ('u2', 1),
               'mono16': ('u2', 1), '32FC1': ('f4', 1)}
    if msg.encoding not in layouts:
        raise ValueError(f'Unsupported Image encoding: {msg.encoding}')
    code, channels = layouts[msg.encoding]
    dtype = np.dtype(('>' if msg.is_bigendian else '<') + code)
    row_bytes = msg.width * channels * dtype.itemsize
    if min(msg.width, msg.height) <= 0 or msg.step < row_bytes or len(msg.data) < msg.step * msg.height:
        raise ValueError('Invalid Image dimensions, step or truncated data')
    arr = np.ndarray((msg.height, msg.width, channels), dtype=dtype,
                     buffer=msg.data, strides=(msg.step, channels*dtype.itemsize, dtype.itemsize)).copy()
    if msg.encoding in ('16UC1', 'mono16', '32FC1'):
        out = arr[..., 0].astype(np.float32)
        if msg.encoding != '32FC1':
            out *= depth_scale
        out[~np.isfinite(out) | (out <= 0)] = 0
        return out
    if channels == 1:
        return np.repeat(arr, 3, axis=2)
    return arr[..., :3][..., ::-1].copy() if msg.encoding.startswith('bgr') else arr[..., :3].copy()


def decode_cloud(msg, max_points=80000):
    """Decode packed Livox/organized PointCloud2 without assuming XYZ offsets."""
    codes = {1:'i1', 2:'u1', 3:'i2', 4:'u2', 5:'i4', 6:'u4', 7:'f4', 8:'f8'}
    fields = {f.name:f for f in msg.fields}
    if not all(n in fields for n in ('x', 'y', 'z')):
        raise ValueError('PointCloud2 has no XYZ fields')
    if msg.width == 0 or msg.height == 0:
        return np.empty((0, 3), np.float32)
    if msg.point_step <= 0 or msg.row_step < msg.width*msg.point_step or len(msg.data) < msg.row_step*msg.height:
        raise ValueError('Invalid PointCloud2 strides or truncated data')
    xyz = []
    for name in ('x', 'y', 'z'):
        f = fields[name]
        if f.datatype not in codes or f.count != 1:
            raise ValueError(f'Unsupported PointCloud2 field: {name}')
        dtype = np.dtype(('>' if msg.is_bigendian else '<') + codes[f.datatype])
        if f.offset < 0 or f.offset + dtype.itemsize > msg.point_step:
            raise ValueError(f'Invalid PointCloud2 field offset: {name}')
        xyz.append(np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                              offset=f.offset, strides=(msg.row_step, msg.point_step)).ravel())
    out = np.column_stack(xyz).astype(np.float32)
    out = out[np.isfinite(out).all(axis=1)]
    if len(out) > max_points:
        out = out[np.linspace(0, len(out)-1, max_points, dtype=int)]
    return out


def camera_metadata(msg):
    K = np.array(msg.k, dtype=float).reshape(3, 3)
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.isfinite(K).all():
        raise ValueError('CameraInfo has invalid intrinsics')
    return dict(K=K, D=np.array(msg.d, dtype=float), model=msg.distortion_model,
                width=msg.width, height=msg.height)


@dataclass(frozen=True)
class Sample:
    value: object
    stamp: float | None
    frame: str
    received: float
    seq: int


class InputBuffer:
    def __init__(self, retain_seconds=3):
        self.lock = threading.Lock()
        self.streams = {}
        self.counts = {}
        self.errors = {}
        self.retain = retain_seconds

    def push(self, key, value, stamp, frame, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            self.counts[key] = self.counts.get(key, 0)+1
            stream = self.streams.setdefault(key, deque(maxlen=1000 if key in ('odom','joints','sport') else 40))
            stream.append(Sample(value, stamp, frame, now, self.counts[key]))
            while len(stream)>1 and now-stream[0].received > self.retain:
                stream.popleft()
            self.errors.pop(key, None)

    def report_error(self, key, error):
        with self.lock:
            self.errors[key] = str(error)

    def freeze(self):
        """Take a consistent processing snapshot while the ROS thread continues."""
        frozen=InputBuffer(self.retain)
        with self.lock:
            frozen.streams={key:deque(items) for key,items in self.streams.items()}
            frozen.counts=self.counts.copy(); frozen.errors=self.errors.copy()
        return frozen

    def latest(self, key, fresh=None, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            s = self.streams.get(key)
            sample = s[-1] if s else None
            return sample if sample and (fresh is None or now-sample.received <= fresh) else None

    def nearest(self, key, stamp, tolerance, fresh, now=None):
        if stamp is None:
            return None
        now = time.monotonic() if now is None else now
        with self.lock:
            items = [s for s in self.streams.get(key, []) if s.stamp is not None and now-s.received <= fresh]
            best = min(items, key=lambda s:abs(s.stamp-stamp)) if items else None
            return best if best and abs(best.stamp-stamp) <= tolerance else None

    def status(self, keys, fresh, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            out = {}
            for key in keys:
                items = self.streams.get(key, [])
                s = items[-1] if items else None
                hz = (len(items)-1)/max(.001, items[-1].received-items[0].received) if len(items)>1 else 0.
                persistent=key=='tf_static'
                out[key] = dict(received=self.counts.get(key,0), live=bool(s and (persistent or now-s.received<=fresh)),
                                age_seconds=round(max(0,now-s.received),3) if s else None,
                                stamp=s.stamp if s else None, frame=s.frame if s else None,
                                hz=round(hz,2) if s and now-s.received<=fresh else 0., persistent=persistent,error=self.errors.get(key))
            return out


class TransformGraph:
    def __init__(self):
        self.edges = {}
        self.lock = threading.Lock()

    def add(self, parent, child, translation, quaternion_xyzw, stamp=None, received=None):
        p = np.asarray(translation, dtype=float); q = np.asarray(quaternion_xyzw, dtype=float)
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or np.linalg.norm(q)<1e-8:
            raise ValueError('Invalid transform')
        T = np.eye(4); T[:3,:3] = Rotation.from_quat(q).as_matrix(); T[:3,3] = p
        with self.lock:
            self.edges[(parent.lstrip('/'),child.lstrip('/'))] = (T, stamp, received)

    def lookup(self, target, source, stamp=None, tolerance=.2, fresh=1.5, now=None):
        target = target.lstrip('/'); source = source.lstrip('/')
        if not source or not target:
            return None
        now = time.monotonic() if now is None else now
        with self.lock:
            adj = {}
            for (parent,child),(T,t,received) in self.edges.items():
                if t is not None and (stamp is None or abs(t-stamp)>tolerance or received is None or now-received>fresh):
                    continue
                adj.setdefault(child,[]).append((parent,T))
                adj.setdefault(parent,[]).append((child,np.linalg.inv(T)))
        queue = deque([(source,np.eye(4))]); seen = {source}
        while queue:
            frame,T = queue.popleft()
            if frame==target:
                return T
            for nxt,edge in adj.get(frame,[]):
                if nxt not in seen:
                    seen.add(nxt); queue.append((nxt,edge@T))
        return None


def transform_points(points, T):
    return points@T[:3,:3].T + T[:3,3]


def pinhole_rgb(rgb, info):
    if info['model'] not in ('', 'plumb_bob', 'rational_polynomial'):
        raise ValueError(f"Unsupported camera distortion: {info['model']}")
    if rgb.shape[:2] != (info['height'],info['width']):
        raise ValueError('RGB size does not match CameraInfo')
    return cv2.undistort(rgb, info['K'], info['D']) if np.any(info['D']) else rgb.copy()


def align_depth(depth, info, color_info, color_from_depth, rectified=True):
    """Project real depth into undistorted RGB pixels, with a nearest-Z buffer."""
    if depth.shape != (info['height'],info['width']):
        raise ValueError('Depth size does not match CameraInfo')
    ys,xs = np.where((depth>.1) & (depth<30))
    uv = np.column_stack([xs,ys]).astype(np.float64)
    if not rectified and info['model'] not in ('','plumb_bob','rational_polynomial'):
        raise ValueError('Unsupported raw-depth distortion')
    rays = cv2.undistortPoints(uv[:,None,:], info['K'], None if rectified else info['D']).reshape(-1,2) if len(uv) else np.empty((0,2))
    z = depth[ys,xs]
    points = transform_points(np.column_stack([rays*z[:,None],z]), color_from_depth)
    valid = np.isfinite(points).all(axis=1) & (points[:,2]>.1)
    points = points[valid]; z = points[:,2]
    K = color_info['K']; h,w = color_info['height'],color_info['width']
    px = np.rint(points[:,:2]/z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int)
    valid = (px[:,0]>=0)&(px[:,0]<w)&(px[:,1]>=0)&(px[:,1]<h)
    out = np.full(h*w,np.inf,np.float32)
    np.minimum.at(out,px[valid,1]*w+px[valid,0],z[valid])
    out[~np.isfinite(out)] = 0
    return out.reshape(h,w)
