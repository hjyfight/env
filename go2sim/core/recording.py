"""Session recorder producing environment-specific videos, logs, maps, and evaluation JSON artifacts."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import shutil
import cv2
import numpy as np
from .world import ROOT
from .calibration import sensor_comparison


class Recorder:
    def __init__(self, sim, output=None):
        stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        output_root = ROOT / sim.environment['output_root'] if sim.environment else ROOT / 'outputs'
        self.directory = Path(output) if output else output_root / f'{stamp}_{sim.scene}'
        self.directory.mkdir(parents=True, exist_ok=False)
        self.log = (self.directory / 'telemetry.jsonl').open('w', encoding='utf-8')
        self.video = cv2.VideoWriter(str(self.directory / 'demo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), sim.cfg['simulation']['sensor_hz'], (1280, 720))
        if not self.video.isOpened():
            self.log.close()
            raise RuntimeError('MP4 video writer is unavailable')
        (self.directory / 'config.json').write_text(json.dumps(sim.cfg, ensure_ascii=False, indent=2), encoding='utf-8')
        (self.directory / 'environment.json').write_text(json.dumps(sim.environment or {'id': 'combined', 'module': sim.module}, ensure_ascii=False, indent=2), encoding='utf-8')
        (self.directory / 'scene_layout.json').write_text(json.dumps(sim.layout, ensure_ascii=False, indent=2), encoding='utf-8')
        if hasattr(sim, 'world_path'):
            shutil.copytree(sim.world_path.parent, self.directory / 'gazebo_world')
            for path in [self.directory / 'gazebo_world/world.sdf', self.directory / 'gazebo_world/robot/go2.urdf']:
                path.write_text(path.read_text(encoding='utf-8').replace(str(sim.world_path.parent), str((self.directory / 'gazebo_world').resolve())), encoding='utf-8')
        self.extra_logs = {}
        if sim.module != 'mapping':
            self.extra_logs['fusion_results'] = (self.directory / 'fusion_results.jsonl').open('w', encoding='utf-8')
        if sim.module != 'fusion':
            for name in ['dynamic_tracks', 'scene_changes']:
                self.extra_logs[name] = (self.directory / f'{name}.jsonl').open('w', encoding='utf-8')
            (self.directory / 'scene_reference.json').write_text(
                json.dumps(dict(source='Authored scene reference; not a perception estimate', objects=sim.scene_reference), ensure_ascii=False, indent=2),
                encoding='utf-8',
            )
        self.frames = 0
        self.last = None
        self.last_ghost_compare = None
        self.last_fusion_compare = None
        self.preview_rank = (-1, -1, -999, -1)

    @staticmethod
    def spatial_image(state, images, sim, width, height):
        panel = cv2.resize(images['map'], (width, height), interpolation=cv2.INTER_NEAREST)
        bounds = sim.mapping.bounds

        def pixel(xy):
            return (
                int(np.clip((xy[0] - bounds[0]) / (bounds[1] - bounds[0]) * width, 0, width - 1)),
                int(np.clip((bounds[3] - xy[1]) / (bounds[3] - bounds[2]) * height, 0, height - 1)),
            )

        if sim.module == 'fusion':
            for point in state['point_preview']:
                cv2.circle(panel, pixel(point), 1, (100, 140, 139), -1)
        else:
            # Overlay temporal red/green changes & movable obstacle bays on recorded modeling spatial map.
            changes = state.get('changes') or {}
            for xy in changes.get('highlight_added_xy', []):
                cv2.circle(panel, pixel(xy), 2, (255, 92, 92), -1)
            for xy in changes.get('highlight_cleared_xy', []):
                cv2.circle(panel, pixel(xy), 2, (92, 240, 165), -1)
            for mob in (state.get('modeling_eval') or {}).get('movable_obstacles', []):
                cv2.circle(panel, pixel(mob['active_xy']), 6, (255, 220, 80), 2)
        for tr in state['tracks']:
            color = (75, 176, 255) if tr['kind'] == 'person' else (255, 159, 68)
            if len(tr['history']) > 1:
                cv2.polylines(panel, [np.array([pixel(p) for p in tr['history']], np.int32)], False, color, 1)
            cv2.circle(panel, pixel(tr['position']), 5, color, -1)
            cv2.putText(panel, str(tr['id']), pixel(tr['position']), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        cv2.circle(panel, pixel(state['robot']['position']), 5, (70, 240, 185), -1)
        return panel

    def write(self, frame, state, images, sim):
        self.log.write(json.dumps(state, ensure_ascii=False, allow_nan=False) + '\n')
        if 'fusion_results' in self.extra_logs:
            self.extra_logs['fusion_results'].write(
                json.dumps(dict(time=frame.time, coordinate_frame='map', observations=state['observations'], fusion_eval=state.get('fusion_eval')), allow_nan=False) + '\n'
            )
        if 'dynamic_tracks' in self.extra_logs:
            self.extra_logs['dynamic_tracks'].write(json.dumps(dict(time=frame.time, coordinate_frame='map', tracks=state['tracks']), allow_nan=False) + '\n')
            self.extra_logs['scene_changes'].write(json.dumps(sim.history.last_changes, allow_nan=False) + '\n')
        if 'ghost_compare' in images:
            self.last_ghost_compare = images['ghost_compare']
        if 'fusion_compare' in images:
            self.last_fusion_compare = images['fusion_compare']

        canvas = np.full((720, 1280, 3), 18, np.uint8)
        if sim.module == 'fusion':
            fe = state.get('fusion_eval') or {}
            cfg = fe.get('config') or {}
            main_panel = images.get('fusion_compare', images['fusion'])
            canvas[:480, :853] = cv2.resize(main_panel, (853, 480))
            canvas[480:, :426] = cv2.resize(images['rgb'], (426, 240))
            proj = images.get('projection', images.get('depth', images['overview']))
            canvas[480:, 426:853] = cv2.resize(proj, (427, 240))
            canvas[:240, 853:] = cv2.resize(images['overview'], (427, 240))
            err_txt = f"{fe['mean_fusion_error_m']:.3f}m" if fe.get('mean_fusion_error_m') is not None else 'N/A'
            lines = [
                '01 / PERCEPTION FUSION',
                state['scene'].upper(),
                f"Mode: {cfg.get('perception_mode', 'fusion').upper()}",
                f"Assoc rate: {fe.get('cross_modal_association_rate_pct', 0):.1f}%",
                f"Mean error: {err_txt}",
                f"FOV LiDAR pts: {fe.get('fov_lidar_points', 0)}",
                f"Detections / Fused: {state['detections']} / {state['fused']}",
                'RGB + DEPTH + LIDAR',
                state.get('engine', 'MuJoCo'),
            ]
        elif sim.module == 'mapping':
            me = state.get('modeling_eval') or {}
            canvas[:480, :853] = self.spatial_image(state, images, sim, 853, 480)
            if 'ghost_compare' in images:
                canvas[480:, :853] = cv2.resize(images['ghost_compare'], (853, 240))
            else:
                canvas[480:, :426] = cv2.resize(images['fusion'], (426, 240))
            canvas[:240, 853:] = cv2.resize(images['overview'], (427, 240))
            lines = [
                '02 / ENVIRONMENT MODELING',
                state['scene'].upper(),
                f"Observed: {me.get('observed_cells', 0)} cells ({me.get('observed_area_m2', 0):.1f}m2)",
                f"Static consistency: {me.get('static_structure_consistency_pct', 0):.1f}%",
                f"Ghost suppress: {me.get('ghost_suppression_rate_pct') if me.get('ghost_suppression_rate_pct') is not None else 'N/A'}%",
                f"Dynamic targets: {len(state['tracks'])} / {state['actor_count']}",
                f"Scene events: {sim.history.total_events}",
                f"Movable obs: {len(me.get('movable_obstacles', []))}",
                state.get('engine', 'MuJoCo'),
            ]
        else:
            canvas[:480, :853] = cv2.resize(images['overview'], (853, 480))
            canvas[480:, :426] = cv2.resize(images['fusion'], (426, 240))
            depth_color = cv2.applyColorMap(np.uint8(np.clip(frame.depth / 12, 0, 1) * 255), cv2.COLORMAP_TURBO)[:, :, ::-1]
            canvas[480:, 426:853] = cv2.resize(depth_color, (427, 240))
            canvas[:264, 853:] = self.spatial_image(state, images, sim, 427, 264)
            lines = [
                'GO2 / SIMULATION LAB',
                state['scene'].upper(),
                f"Robot travel: {state['robot']['distance']:.2f}m",
                f"Moving actors: {state['actor_count']}",
                f"Tracks: {len(state['tracks'])}",
                f"Fused observations: {state['fused']}",
                f"Lidar points: {state['point_count']}",
                'RGB + DEPTH + LIDAR',
                state.get('engine', 'MuJoCo'),
            ]
        for i, line in enumerate(lines):
            cv2.putText(canvas, line, (868, 285 + i * 38), cv2.FONT_HERSHEY_SIMPLEX, .52, (215, 228, 233), 1, cv2.LINE_AA)
        self.video.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        rank = (state['fused'], sum(tr['observed'] for tr in state['tracks']), -sum(not tr['observed'] for tr in state['tracks']), min(self.frames, 20))
        if rank > self.preview_rank:
            cv2.imwrite(str(self.directory / 'preview.jpg'), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            self.preview_rank = rank
        if self.frames % 50 == 0:
            extra = dict(sensor_timestamps_json=json.dumps(frame.timestamps))
            if frame.raw_depth is not None:
                extra.update(raw_depth_m=frame.raw_depth, raw_depth_K=frame.raw_depth_K)
            np.savez_compressed(
                self.directory / 'sensors_latest.npz',
                rgb=frame.rgb, depth_m=frame.depth, points_world=frame.points, K=frame.K,
                camera_origin=frame.camera_origin, optical_to_world=frame.camera_rotation,
                lidar_origin=frame.lidar_origin, lidar_to_world=frame.lidar_rotation,
                simulation_time=frame.time, **extra,
            )
        self.frames += 1
        self.last = state

    def close(self, sim, error=None):
        self.video.release()
        self.log.close()
        for stream in self.extra_logs.values():
            stream.close()
        fusion_eval_report = None
        modeling_eval_report = None
        if sim.module != 'mapping' and getattr(sim, 'fusion_pipeline', None) is not None:
            fusion_eval_report = sim.fusion_pipeline.export_evaluation(sim.scene, sim.cfg)
            fusion_eval_report['scenario_profile'] = sim.layout.get('scenario_profile', {})
            (self.directory / 'fusion_evaluation.json').write_text(json.dumps(fusion_eval_report, ensure_ascii=False, indent=2), encoding='utf-8')
            if self.last_fusion_compare is not None:
                cv2.imwrite(str(self.directory / 'fusion_compare.png'), cv2.cvtColor(self.last_fusion_compare, cv2.COLOR_RGB2BGR))
        if sim.module != 'fusion':
            np.save(self.directory / 'occupancy.npy', sim.mapping.occupancy())
            cv2.imwrite(str(self.directory / 'map.png'), cv2.cvtColor(sim.mapping.image(), cv2.COLOR_RGB2BGR))
            if self.last_ghost_compare is not None:
                cv2.imwrite(str(self.directory / 'ghost_compare.png'), cv2.cvtColor(self.last_ghost_compare, cv2.COLOR_RGB2BGR))
            if getattr(sim, 'modeling_pipeline', None) is not None:
                modeling_eval_report = sim.modeling_pipeline.export_evaluation(sim.scene)
                (self.directory / 'modeling_evaluation.json').write_text(json.dumps(modeling_eval_report, ensure_ascii=False, indent=2), encoding='utf-8')
        comparison = None
        if sim.module != 'mapping':
            raw_comp = sensor_comparison(sim.cfg, ROOT, self.last)
            matched_rows = [
                r for r in raw_comp['rows']
                if r.get('status', '').startswith('matched')
                or r.get('status') in ('runtime_verified', 'user_confirmed_config_matched')
            ]
            comparison = dict(
                overall='matched_parameters_only',
                source=raw_comp.get('source'),
                rows=matched_rows,
            )
        summary = dict(
            environment=sim.environment['id'] if sim.environment else 'combined',
            scene=sim.scene,
            scenario_profile=sim.layout.get('scenario_profile', {}),
            module=sim.module,
            simulation_seconds=sim.data.time,
            recorded_frames=self.frames,
            metrics=sim.metrics(),
            scene_events=sim.history.total_events,
            observed_map_cells=int(sim.mapping.observed.sum()),
            error=error,
            map_bounds=sim.mapping.bounds,
            map_resolution=sim.mapping.resolution,
        )
        if comparison is not None:
            summary['physical_sensor_calibration'] = comparison.get('overall', 'matched_parameters_only')
        if fusion_eval_report is not None:
            summary['fusion_evaluation'] = dict(
                cross_modal_association_rate_pct=fusion_eval_report['cross_modal_association_rate_pct'],
                mean_fusion_error_m=fusion_eval_report['mean_fusion_error_m'],
                error_reduction_vs_single_pct=fusion_eval_report['error_reduction_vs_single_pct'],
            )
        if modeling_eval_report is not None:
            summary['modeling_evaluation'] = dict(
                static_structure_consistency_pct=modeling_eval_report['static_structure_consistency_pct'],
                static_mapping_recall_pct=modeling_eval_report['static_mapping_recall_pct'],
                ghost_suppression_rate_pct=modeling_eval_report['ghost_suppression_rate_pct'],
                relocation_events_detected=modeling_eval_report['temporal_changes']['relocation_events_detected'],
            )
        summary.update(engine=sim.engine, scene_provenance=sim.layout['provenance'], scene_sha256=sim.layout['sha256'])
        summary['separation'] = sim.separation.status()
        if comparison is not None:
            (self.directory / 'sensor_comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
        if hasattr(sim, 'log_path'):
            shutil.copyfile(sim.log_path, self.directory / 'gazebo.log')
        (self.directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        title = sim.environment['short_title'] if sim.environment else 'Go2 综合开发演示'
        report = f'# {title} — 单次运行记录\n\n场景：{sim.scene}（{sim.layout.get("scenario_profile", {}).get("title", sim.layout["name"])}）；录制帧数：{self.frames}。\n\n'
        if sim.module == 'fusion' and fusion_eval_report:
            report += (
                f'跨模态关联率：{fusion_eval_report["cross_modal_association_rate_pct"]}%；'
                f'融合平均定位误差：{fusion_eval_report["mean_fusion_error_m"]} m；'
                f'累计融合观测：{sim.fused_total}。\n\n'
                '[演示录像](demo.mp4) · [融合前后对照](fusion_compare.png) · [预览图](preview.jpg) · [融合评测](fusion_evaluation.json) · [运行指标](summary.json)\n\n'
            )
        elif sim.module == 'mapping' and modeling_eval_report:
            report += (
                f'已观测栅格：{modeling_eval_report["observed_cells"]}（{modeling_eval_report["observed_area_m2"]} m²）；'
                f'静态结构建图一致度：{modeling_eval_report["static_structure_consistency_pct"]}%；'
                f'动态鬼影抑制率：{modeling_eval_report["ghost_suppression_rate_pct"]}%；'
                f'时序变化事件：{sim.history.total_events}。\n\n'
                '[演示录像](demo.mp4) · [占据地图](map.png) · [鬼影对照](ghost_compare.png) · [建模评测](modeling_evaluation.json) · [运行指标](summary.json)\n\n'
            )
        else:
            report += f'最大同时观测跟踪数：{sim.max_tracks}；累计融合观测：{sim.fused_total}；地图观测格数：{sim.mapping.observed.sum()}；时序事件：{sim.history.total_events}。\n\n'
            report += '[演示录像](demo.mp4) · [预览图](preview.jpg) · [运行指标](summary.json)\n\n'
        report += f'仿真引擎：{summary["engine"]}。场地来源：{sim.layout["provenance"]["status"]}。\n\n'
        if comparison is not None:
            report += '[虚实传感器一致参数对照](sensor_comparison.json) · [场地配置及资料来源](scene_layout.json)\n\n'
        else:
            report += '[场地配置及资料来源](scene_layout.json)\n\n'
        if error:
            report += f'\n运行错误：{error}\n'
        (self.directory / 'run_report.md').write_text(report, encoding='utf-8')
        return self.directory
