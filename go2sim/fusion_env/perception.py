"""Fusion-only modality selection, cross-modal recovery and visualization."""
import cv2
import numpy as np
from ..core.sensors import project, unproject
from ..core.body_boxes import set_target_display_boxes
from ..core.observations import (Detection, detect_rgb, fuse, merge_fragments,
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

    # Cross-modal recovery:
    # - In low-light (dark RGB), LiDAR + Depth recover targets without RGB color cues.
    # - In bright daylight, require weak RGB target appearance inside the projected 3-D box so
    #   distant/partially-occluded targets are still recovered while static tree trunks/pillars are rejected.
    rgb_degraded = bool(degradations.get('low_light'))
    hsv = None if rgb_degraded else cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)

    def _rgb_confirms(det):
        if rgb_degraded:
            return True
        x, y, w, h = det.bbox
        patch = hsv[max(0, y):y + h, max(0, x):x + w]
        if patch.size == 0:
            return False
        if det.kind == 'person':
            hits = cv2.inRange(patch, np.array((96, 90, 45)), np.array((127, 255, 255)))
        else:
            hits = cv2.inRange(patch, np.array((0, 135, 60)), np.array((22, 255, 255)))
        return int(np.count_nonzero(hits)) >= 6

    if rgb_degraded or degradations.get('depth_noise') or len(fused) == 0:
        lidar_dets = detect_lidar_clusters(frame)
        for ld in lidar_dets:
            if ld.position is None or not _rgb_confirms(ld):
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
            if not _rgb_confirms(dd):
                continue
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
    # Multi-source fusion rejects unlocalized 2D-only noise lacking depth or LiDAR 3D support.
    fused = [d for d in fused if d.position is not None]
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
            tid = f' #{d.track_id}' if d.track_id is not None else ''
            label = f'{d.kind}{tid} [{tag}] L:{d.lidar_count}{dist_txt}'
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


def render_fusion_comparison(frame, pre_dets, fused_dets, pre_mode='rgb_only', eval_summary=None):
    """Render side-by-side before-fusion (single-modal) vs after-fusion (RGB-D+LiDAR) comparison."""
    left_raw = annotate(frame, pre_dets, mode=pre_mode)
    right_raw = annotate(frame, fused_dets, mode='fusion')
    panel_w, panel_h = 452, 290
    left = cv2.resize(left_raw, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
    right = cv2.resize(right_raw, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

    stats = (eval_summary or {}).get('frame_mode_stats', {})
    pre_st = stats.get(pre_mode, {})
    fus_st = stats.get('fusion', {})
    pre_loc = pre_st.get('localized', sum(d.position is not None for d in pre_dets))
    pre_miss = pre_st.get('missed_in_fov', 0)
    pre_err = pre_st.get('mean_error_m')
    fus_loc = fus_st.get('localized', sum(d.position is not None for d in fused_dets))
    fus_miss = fus_st.get('missed_in_fov', 0)
    fus_err = fus_st.get('mean_error_m')
    reduction = (eval_summary or {}).get('error_reduction_vs_single_pct')

    mode_titles = {
        'rgb_only': 'RGB-ONLY',
        'depth_only': 'DEPTH-ONLY',
        'lidar_only': 'LIDAR-ONLY',
    }
    pre_tag = mode_titles.get(pre_mode, pre_mode.upper())
    pre_err_txt = f'{pre_err:.2f}m' if pre_err is not None else 'N/A'
    fus_err_txt = f'{fus_err:.2f}m' if fus_err is not None else 'N/A'
    red_txt = f' (-{reduction:.0f}%)' if reduction is not None and reduction > 0 else ''

    # Overlay concise status strips at the bottom of each panel so differences read at a glance.
    cv2.rectangle(left, (0, panel_h - 28), (panel_w, panel_h), (24, 18, 22), -1)
    cv2.putText(
        left,
        f'LOC: {pre_loc}  |  FOV MISS: {pre_miss}  |  ERR: {pre_err_txt}',
        (10, panel_h - 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 155, 145) if pre_miss > 0 else (235, 200, 150), 1, cv2.LINE_AA,
    )
    cv2.rectangle(right, (0, panel_h - 28), (panel_w, panel_h), (14, 28, 24), -1)
    cv2.putText(
        right,
        f'LOC: {fus_loc}  |  FOV MISS: {fus_miss}  |  ERR: {fus_err_txt}{red_txt}',
        (10, panel_h - 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (115, 242, 190), 1, cv2.LINE_AA,
    )

    header_h = 38
    gap = 12
    canvas = np.full((panel_h + header_h + 10, panel_w * 2 + gap + 20, 3), [13, 21, 30], np.uint8)
    canvas[header_h:header_h + panel_h, 10:10 + panel_w] = left
    canvas[header_h:header_h + panel_h, 10 + panel_w + gap:10 + panel_w * 2 + gap] = right
    cv2.rectangle(canvas, (10, header_h), (10 + panel_w - 1, header_h + panel_h - 1), (110, 62, 66), 1)
    cv2.rectangle(canvas, (10 + panel_w + gap, header_h), (10 + panel_w * 2 + gap - 1, header_h + panel_h - 1), (56, 128, 102), 1)
    cv2.putText(canvas, f'BEFORE FUSION ({pre_tag})', (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 150, 140), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'AFTER FUSION (RGB-D + LIDAR)', (14 + panel_w + gap, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (115, 242, 190), 1, cv2.LINE_AA)
    return canvas


