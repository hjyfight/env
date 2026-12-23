"""Fusion-only modality selection, cross-modal recovery and visualization."""
import cv2
import numpy as np
from ..core.sensors import project, unproject
from ..core.body_boxes import set_target_display_boxes
from ..core.observations import (Detection, Track, Tracker, detect_rgb, fuse, merge_fragments,
                                 detect_lidar_clusters, detect_depth_clusters, _estimate_rgb_mono)


def perceive_by_mode(frame, mode='fusion', degradations=None):
    """Run perception in the selected modality mode (fusion / rgb_only / depth_only / lidar_only)."""
    degradations = degradations or {}
    if mode == 'rgb_only':
        dets = detect_rgb(frame.rgb)
        for d in dets:
            pos = _estimate_rgb_mono(d.kind, d.bbox, frame)
            d.rgb_mono_position = pos
            d.position = pos
            d.source = 'rgb_only'
        return set_target_display_boxes(frame, merge_fragments(dets), mode)

    if mode == 'depth_only':
        # Prefer RGB-agnostic depth clustering, supplemented by mask-aligned depth only if depth clusters exist.
        dets = detect_depth_clusters(frame)
        return set_target_display_boxes(frame, merge_fragments(dets), mode)

    if mode == 'lidar_only':
        dets = detect_lidar_clusters(frame)
        return set_target_display_boxes(frame, merge_fragments(dets), mode)

    # Full multi-source fusion mode:
    rgb_dets = detect_rgb(frame.rgb)
    fused = fuse(frame, rgb_dets)

    # Under low-light (or whenever RGB misses compact objects visible to LiDAR + Depth),
    # cross-modal recovery leverages LiDAR 3-D clusters + aligned depth so fusion stays robust!
    if degradations.get('low_light') or len(fused) == 0:
        lidar_dets = detect_lidar_clusters(frame)
        for ld in lidar_dets:
            if ld.position is None:
                continue
            already = any(
                d.position is not None and np.linalg.norm(d.position[:2] - ld.position[:2]) < 0.85
                for d in fused
            )
            if already:
                continue
            # Check aligned depth inside the projected LiDAR cluster box for depth+lidar fusion.
            ys, xs = np.where(ld.mask & (frame.depth > 0.2))
            if len(xs) >= 8:
                depths = frame.depth[ys, xs]
                med = float(np.median(depths))
                spread = float(np.median(np.abs(depths - med)))
                keep = abs(depths - med) < max(.25, med * .045, spread * 1.8)
                cam_pts = unproject(np.column_stack([xs[keep], ys[keep]]), depths[keep], frame.camera_origin, frame.camera_rotation, frame.K)
                if len(cam_pts):
                    cam_pos = np.median(cam_pts, axis=0)
                    if np.linalg.norm(cam_pos[:2] - ld.position[:2]) < 0.9:
                        ld.camera_position = cam_pos
                        cam_var = (.045 + .008 * med**2 + 1.8 * max(0.0, spread - 0.025))**2
                        lid_var = (.045 + .012 * med)**2
                        ld.position = (cam_pos / cam_var + ld.lidar_position / lid_var) / (1 / cam_var + 1 / lid_var)
                        ld.source = 'depth+lidar'
            if ld.source == 'lidar_only':
                ld.source = 'lidar_recovery'
            fused.append(ld)
        fused = merge_fragments(fused)
        # Depth remains an independent recovery channel when sparse LiDAR misses a compact target.
        for dd in detect_depth_clusters(frame):
            near = [d for d in fused if d.position is not None
                    and np.linalg.norm(d.position[:2] - dd.position[:2]) < .75]
            if not near:
                fused.append(dd)
            else:
                existing = min(near, key=lambda d: np.linalg.norm(d.position[:2] - dd.position[:2]))
                if existing.source not in ('rgbd+lidar', 'rgbd', 'rgb+lidar') and existing.lidar_position is not None:
                    # Resolve partial LiDAR shape classifications with dense depth geometry.
                    existing.kind = dd.kind
                    existing.camera_position = dd.position
                    existing.position = dd.position * .65 + existing.lidar_position * .35
                    existing.source = 'depth+lidar'
        fused = merge_fragments(fused)
    return set_target_display_boxes(frame, fused, mode)


def annotate(frame, detections, mode='fusion', degradations=None):
    rgb = frame.rgb.copy()
    h, w = rgb.shape[:2]
    show_lidar = mode in ('fusion', 'lidar_only')
    if show_lidar and len(frame.points):
        uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K)
        valid = (z > .1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        for u, v in uv[valid][::3].astype(int):
            cv2.circle(rgb, (u, v), 1, (60, 235, 187), -1)
    source_tag = {
        'rgbd+lidar': 'RGB-D+LiDAR',
        'depth+lidar': 'Depth+LiDAR',
        'rgb+lidar': 'RGB+LiDAR',
        'rgbd': 'RGB-D',
        'rgb_only': 'RGB-Mono',
        'depth_only': 'Depth',
        'lidar_only': 'LiDAR',
        'lidar_recovery': 'LiDAR-Rec',
    }
    for d in detections:
        x, y, bw, bh = d.display_bbox or d.bbox
        color = (75, 176, 255) if d.kind == 'person' else (255, 159, 68)
        if d.source in ('depth+lidar', 'lidar_recovery'):
            color = (110, 240, 180)
        cv2.rectangle(rgb, (x, y), (x + bw, y + bh), color, 2)
        tag = source_tag.get(d.source, d.source)
        dist_txt = ''
        if d.position is not None:
            dist = float(np.linalg.norm(d.position - frame.camera_origin))
            dist_txt = f' {dist:.1f}m'
        if d.confidence is not None:
            label = f'{d.kind} {d.confidence:.0%}'
            if d.position is not None:
                label += f' {np.linalg.norm(d.position):.1f}m'
        else:
            label = f'{d.kind} #{d.track_id or "?"} [{tag}] L:{d.lidar_count}{dist_txt}'
        cv2.putText(rgb, label, (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)
    return rgb


def render_projection_view(frame):
    """Render aligned depth heatmap overlaid with extrinsic-projected LiDAR returns."""
    depth_norm = np.uint8(np.clip(frame.depth / 12.0, 0.0, 1.0) * 255)
    canvas = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    canvas[frame.depth <= 0.01] = [14, 22, 30]
    h, w = frame.depth.shape
    if len(frame.points):
        uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K)
        px = np.rint(uv).astype(int)
        valid = (z > 0.15) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        idx = np.flatnonzero(valid)[::2]
        for i in idx:
            u, v = int(px[i, 0]), int(px[i, 1])
            d_cam = float(frame.depth[v, u])
            d_lid = float(z[i])
            if d_cam > 0.15 and abs(d_cam - d_lid) < 0.35:
                col = (90, 255, 195)   # depth-lidar consistent
            elif d_cam <= 0.15:
                col = (255, 225, 110)  # lidar fills depth hole
            else:
                col = (255, 115, 95)   # occlusion/boundary delta
            cv2.circle(canvas, (u, v), 2, col, -1)
    cv2.rectangle(canvas, (6, 6), (260, 26), (16, 26, 34), -1)
    cv2.putText(canvas, 'DEPTH + LIDAR EXTRINSIC ALIGN', (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 240, 220), 1, cv2.LINE_AA)
    return canvas


