"""Read-only truth evaluation of simultaneous single-modal and fused estimates."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..core.sensors import project, unproject

MULTI_SOURCES = ('rgbd+lidar', 'depth+lidar', 'rgb+lidar')


def mean(values, digits=3):
    return round(float(np.mean(values)), digits) if values else None


class FusionEvaluator:
    def __init__(self):
        self.total_localized = 0
        self.total_multi_modal = 0
        self.fusion_errors = []
        self.camera_errors = []
        self.lidar_errors = []
        self.rgb_mono_errors = []
        self.mode_history = {}
        self.condition_history = {}
        self.zone_history = {}
        self.last_summary = {}

    @staticmethod
    def camera_frustum_world(frame, depth_m=4.5):
        h, w = frame.depth.shape
        uv = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
        corners = unproject(uv, np.full(4, depth_m), frame.camera_origin, frame.camera_rotation, frame.K)
        return [frame.camera_origin.round(3).tolist()] + corners.round(3).tolist()

    @staticmethod
    def count_fov_lidar_points(frame):
        if not len(frame.points):
            return 0
        h, w = frame.depth.shape
        uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K)
        return int(((z > .15) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)).sum())

    @staticmethod
    def match(detections, truth):
        localized = [d for d in detections if d.position is not None]
        if not localized or not truth:
            return {}
        cost = np.array([[np.linalg.norm(d.position[:2] - np.asarray(g['position'][:2]))
                          if d.kind == g['kind'] else 1e6 for g in truth] for d in localized])
        rows, cols = linear_sum_assignment(cost)
        return {int(j): localized[i] for i, j in zip(rows, cols) if cost[i, j] <= 3.5}

    @staticmethod
    def error(position, truth):
        return float(np.linalg.norm(position[:2] - np.asarray(truth['position'][:2]))) if position is not None else None

    @staticmethod
    def xy(position):
        return np.asarray(position[:2]).round(2).tolist() if position is not None else None

    def evaluate(self, frame, detections, tracks, truth, fusion_cfg, modes=None):
        truth = truth or []
        mode = fusion_cfg['perception_mode']
        modes = modes or {mode: detections}
        matches = {m: self.match(ds, truth) for m, ds in modes.items()}
        fused = modes.get('fusion', [])
        localized = [d for d in fused if d.position is not None]
        multi = sum(d.source in MULTI_SOURCES for d in localized)
        self.total_localized += len(localized)
        self.total_multi_modal += multi
        rows = []
        frame_errors = {m: [] for m in modes}
        paired_fusion, paired_rgb = [], []
        frame_cam, frame_lid = [], []
        condition = '+'.join(k for k, v in fusion_cfg['degradations'].items() if v) or 'nominal'
        condition_modes = self.condition_history.setdefault(condition, {})
        active_zone = fusion_cfg.get('active_zone')
        zone_modes = self.zone_history.setdefault(active_zone['id'], {}) if active_zone else None
        for j in sorted(set().union(*(set(v) for v in matches.values()))):
            gt = truth[j]
            ds = {m: mt.get(j) for m, mt in matches.items()}
            fd, rd, ld, dd = (ds.get(m) for m in ('fusion', 'rgb_only', 'lidar_only', 'depth_only'))
            cp = fd.camera_position if fd and fd.camera_position is not None else (dd.position if dd else None)
            lp = fd.lidar_position if fd and fd.lidar_position is not None else (ld.position if ld else None)
            fp = fd.position if fd else None
            rp = rd.position if rd else None
            errs = {m: self.error(d.position, gt) for m, d in ds.items() if d is not None}
            for m, e in errs.items():
                frame_errors[m].append(e)
            cam_err, lid_err = self.error(cp, gt), self.error(lp, gt)
            if cam_err is not None:
                frame_cam.append(cam_err)
            if lid_err is not None:
                frame_lid.append(lid_err)
            if fd and rd:
                paired_fusion.append(errs['fusion'])
                paired_rgb.append(errs['rgb_only'])
            active = ds.get(mode)
            rows.append(dict(
                target_name=gt.get('name', str(j)), track_id=active.track_id if active else None,
                kind=gt['kind'], source=fd.source if fd else 'missed',
                lidar_points=fd.lidar_count if fd else 0,
                distance_m=round(float(np.linalg.norm(fp - frame.camera_origin)), 2) if fp is not None else None,
                rgb_mono_xy=self.xy(rp), camera_xy=self.xy(cp), lidar_xy=self.xy(lp), fused_xy=self.xy(fp),
                truth_xy=self.xy(gt['position']), rgb_mono_err_m=round(errs['rgb_only'], 3) if rd else None,
                camera_err_m=round(cam_err, 3) if cam_err is not None else None,
                lidar_err_m=round(lid_err, 3) if lid_err is not None else None,
                fused_err_m=round(errs['fusion'], 3) if fd else None,
                active_mode_xy=self.xy(active.position) if active else None,
            ))
        self.fusion_errors.extend(frame_errors.get('fusion', []))
        self.rgb_mono_errors.extend(frame_errors.get('rgb_only', []))
        self.camera_errors.extend(frame_cam)
        self.lidar_errors.extend(frame_lid)
        # Geometry-only FOV eligibility; occlusion is not inferred from simulator object IDs.
        visible_indices = set()
        if truth:
            centers = np.array([g['position'] for g in truth], float)
            centers[:, 2] += .8
            uv, z = project(centers, frame.camera_origin, frame.camera_rotation, frame.K)
            h, w = frame.depth.shape
            visible_indices = set(np.flatnonzero((z > .15) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
                                                 & (uv[:, 1] >= 0) & (uv[:, 1] < h)).tolist())
        for m, ds in modes.items():
            histories = [self.mode_history, condition_modes]
            if zone_modes is not None:
                histories.append(zone_modes)
            for history in histories:
                b = history.setdefault(m, dict(frames=0, detections=0, errors=[], eligible=0, matched=0,
                                              paired_single=[], paired_fusion=[]))
                b['frames'] += 1
                b['detections'] += sum(d.position is not None for d in ds)
                b['errors'].extend(frame_errors[m])
                b['eligible'] += len(visible_indices)
                b['matched'] += len(visible_indices & set(matches[m]))
                if m == 'fusion':
                    b['paired_single'].extend(paired_rgb)
                    b['paired_fusion'].extend(paired_fusion)
        b = condition_modes.get('fusion', {})
        single, paired = mean(b.get('paired_single', []), 6), mean(b.get('paired_fusion', []), 6)
        reduction = round((single - paired) / single * 100, 1) if single and paired is not None else None
        depth_delta = None
        if len(frame.points):
            uv, z = project(frame.points, frame.camera_origin, frame.camera_rotation, frame.K)
            px = np.clip(np.rint(uv), -100000, 100000).astype(int)
            h, w = frame.depth.shape
            valid = (z > .2) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            dc = frame.depth[px[valid, 1], px[valid, 0]]
            both = dc > .2
            if both.any():
                depth_delta = round(float(np.median(np.abs(dc[both] - z[valid][both]))), 3)
        stamps = frame.timestamps or dict(rgb=frame.time, depth=frame.time, lidar=frame.time)
        stamp_values = list(stamps.values())
        baseline_mode = mode if mode != 'fusion' else 'rgb_only'
        baseline_dets = modes.get(baseline_mode, [])
        zone_progress = []
        for z in fusion_cfg.get('scenario_zones', []):
            zh = self.zone_history.get(z['id'], {})
            zb_fus = zh.get('fusion', {})
            zb_pre = zh.get('rgb_only', {})
            zone_progress.append(dict(
                id=z['id'],
                index=z['index'],
                name=z['name'],
                short_name=z['short_name'],
                active=bool(active_zone and active_zone['id'] == z['id']),
                visited=bool(zb_fus.get('frames', 0) > 0),
                frames=zb_fus.get('frames', 0),
                pre_mean_error_m=mean(zb_pre.get('errors', [])),
                fusion_mean_error_m=mean(zb_fus.get('errors', [])),
            ))
        summary = dict(
            config=fusion_cfg, condition=condition, baseline_mode=baseline_mode,
            active_zone=active_zone, zone_progress=zone_progress,
            fov_lidar_points=self.count_fov_lidar_points(frame), total_lidar_points=len(frame.points),
            frame_localized=len(localized), frame_multi_modal=multi,
            cross_modal_association_rate_frame_pct=round(multi / len(localized) * 100, 1) if localized else 0.,
            cross_modal_association_rate_pct=round(self.total_multi_modal / self.total_localized * 100, 1) if self.total_localized else 0.,
            frame_fusion_error_m=mean(frame_errors.get('fusion', [])), mean_fusion_error_m=mean(self.fusion_errors[-200:]),
            active_mode_error_m=mean(frame_errors.get(mode, [])),
            mean_camera_error_m=mean(self.camera_errors[-200:]), mean_lidar_error_m=mean(self.lidar_errors[-200:]),
            mean_rgb_mono_error_m=mean(self.rgb_mono_errors[-200:]), error_reduction_vs_single_pct=reduction,
            comparison_basis='Same degraded frame, same truth-matched targets; baseline RGB-only',
            paired_comparison_samples=len(b.get('paired_single', [])),
            depth_lidar_median_delta_m=depth_delta, comparison_rows=rows,
            frame_mode_stats={m: dict(localized=sum(d.position is not None for d in ds),
                                     matched_in_fov=len(visible_indices & set(matches[m])),
                                     missed_in_fov=len(visible_indices - set(matches[m])), mean_error_m=mean(frame_errors[m]))
                              for m, ds in modes.items()},
            camera_frustum_world=self.camera_frustum_world(frame),
            fused_targets_3d=[dict(id=d.track_id, kind=d.kind, source=d.source, position=d.position.round(3).tolist()) for d in localized],
            pre_fusion_targets_3d=[dict(id=d.track_id, kind=d.kind, source=d.source, position=d.position.round(3).tolist())
                                   for d in baseline_dets if d.position is not None],
            active_targets_3d=[dict(id=d.track_id, kind=d.kind, source=d.source, position=d.position.round(3).tolist())
                               for d in detections if d.position is not None],
            sensor_sync=dict(rgb_ready=bool(frame.rgb.size), depth_ready=bool((frame.depth > .15).any()),
                             lidar_ready=bool(len(frame.points)), timestamps=stamps,
                             max_skew_ms=round((max(stamp_values) - min(stamp_values)) * 1000, 2) if stamp_values else None,
                             depth_valid_ratio_pct=round(float((frame.depth > .15).mean() * 100), 1)),
        )
        self.last_summary = summary
        return summary

    @staticmethod
    def stats(history):
        return {m: dict(frames=b['frames'], detections=b['detections'], mean_error_m=mean(b['errors'], 4),
                        p95_error_m=round(float(np.quantile(b['errors'], .95)), 4) if b['errors'] else None,
                        geometric_fov_targets=b['eligible'], matched_in_fov=b['matched'],
                        recall_in_geometric_fov_pct=round(b['matched'] / b['eligible'] * 100, 2) if b['eligible'] else None,
                        paired_comparison_samples=len(b['paired_single']),
                        error_reduction_vs_rgb_pct=round((1 - np.mean(b['paired_fusion']) / np.mean(b['paired_single'])) * 100, 2)
                        if b['paired_single'] and np.mean(b['paired_single']) > 1e-6 else None)
                for m, b in history.items()}

    def export_report(self, scene, cfg):
        return dict(environment='fusion', scene=scene, coordinate_frame='world', error_dimensions='XY Euclidean metres',
                    truth_usage='Evaluation and matching only; never passed to perception or tracking',
                    comparison_basis=self.last_summary.get('comparison_basis'),
                    sensors=dict(camera_model=cfg['camera'].get('model'), lidar_model=cfg['lidar'].get('model'),
                                 rgb_resolution=[cfg['camera']['width'], cfg['camera']['height']],
                                 relative_camera_lidar=cfg.get('relative_camera_lidar')),
                    total_localized_observations=self.total_localized, total_multi_modal_observations=self.total_multi_modal,
                    cross_modal_association_rate_pct=round(self.total_multi_modal / self.total_localized * 100, 2) if self.total_localized else 0.,
                    mean_fusion_error_m=mean(self.fusion_errors, 4), mean_camera_error_m=mean(self.camera_errors, 4),
                    mean_lidar_error_m=mean(self.lidar_errors, 4), mean_rgb_mono_error_m=mean(self.rgb_mono_errors, 4),
                    p95_fusion_error_m=round(float(np.quantile(self.fusion_errors, .95)), 4) if self.fusion_errors else None,
                    error_reduction_vs_single_pct=self.last_summary.get('error_reduction_vs_single_pct'),
                    by_mode=self.stats(self.mode_history),
                    by_condition={k: self.stats(v) for k, v in self.condition_history.items()},
                    by_zone={k: self.stats(v) for k, v in self.zone_history.items()},
                    last_comparison_rows=self.last_summary.get('comparison_rows', []))
