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
        output_root=ROOT/sim.environment['output_root'] if sim.environment else ROOT/'outputs'
        self.directory = Path(output) if output else output_root / f'{stamp}_{sim.scene}'
        self.directory.mkdir(parents=True, exist_ok=False)
        self.log = (self.directory / 'telemetry.jsonl').open('w')
        self.video = cv2.VideoWriter(str(self.directory / 'demo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), sim.cfg['simulation']['sensor_hz'], (1280, 720))
        if not self.video.isOpened():
            self.log.close()
            raise RuntimeError('MP4 video writer is unavailable')
        (self.directory / 'config.json').write_text(json.dumps(sim.cfg, ensure_ascii=False, indent=2))
        (self.directory / 'environment.json').write_text(json.dumps(sim.environment or {'id':'combined','module':sim.module},ensure_ascii=False,indent=2))
        (self.directory / 'scene_layout.json').write_text(json.dumps(sim.layout,ensure_ascii=False,indent=2))
        if hasattr(sim,'world_path'):
            shutil.copytree(sim.world_path.parent,self.directory/'gazebo_world')
            # Mesh paths must point to the archived assets, not a temporary run.
            for path in [self.directory/'gazebo_world/world.sdf',self.directory/'gazebo_world/robot/go2.urdf']:
                path.write_text(path.read_text().replace(str(sim.world_path.parent),str((self.directory/'gazebo_world').resolve())))
        self.extra_logs={}
        if sim.module!='mapping':
            self.extra_logs['fusion_results']=(self.directory/'fusion_results.jsonl').open('w')
        if sim.module!='fusion':
            for name in ['dynamic_tracks','scene_changes']:
                self.extra_logs[name]=(self.directory/f'{name}.jsonl').open('w')
            (self.directory/'scene_reference.json').write_text(json.dumps(dict(source='Authored scene reference; not a perception estimate',objects=sim.scene_reference),ensure_ascii=False,indent=2))
        self.frames = 0; self.last = None; self.preview_rank = (-1,-1,-999,-1)

    @staticmethod
    def spatial_image(state,images,sim,width,height):
        panel=cv2.resize(images['map'],(width,height),interpolation=cv2.INTER_NEAREST)
        bounds=sim.mapping.bounds
        def pixel(xy):
            return (int((xy[0]-bounds[0])/(bounds[1]-bounds[0])*width),int((bounds[3]-xy[1])/(bounds[3]-bounds[2])*height))
        if sim.module=='fusion':
            for point in state['point_preview']:
                cv2.circle(panel,pixel(point),1,(100,140,139),-1)
        for tr in state['tracks']:
            color=(75,176,255) if tr['kind']=='person' else (255,159,68)
            if len(tr['history'])>1:
                cv2.polylines(panel,[np.array([pixel(p) for p in tr['history']],np.int32)],False,color,1)
            cv2.circle(panel,pixel(tr['position']),5,color,-1)
            cv2.putText(panel,str(tr['id']),pixel(tr['position']),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        cv2.circle(panel,pixel(state['robot']['position']),5,(70,240,185),-1)
        return panel

    def write(self, frame, state, images, sim):
        self.log.write(json.dumps(state, ensure_ascii=False, allow_nan=False) + '\n')
        if 'fusion_results' in self.extra_logs:
            self.extra_logs['fusion_results'].write(json.dumps(dict(time=frame.time,coordinate_frame='map',observations=state['observations']),allow_nan=False)+'\n')
        if 'dynamic_tracks' in self.extra_logs:
            self.extra_logs['dynamic_tracks'].write(json.dumps(dict(time=frame.time,coordinate_frame='map',tracks=state['tracks']),allow_nan=False)+'\n')
            self.extra_logs['scene_changes'].write(json.dumps(sim.history.last_changes,allow_nan=False)+'\n')
        canvas = np.full((720, 1280, 3), 20, np.uint8)
        canvas[:480, :853] = cv2.resize(images['overview'], (853, 480))
        canvas[480:, :426] = cv2.resize(images['fusion'], (426, 240))
        depth_color = cv2.applyColorMap(np.uint8(np.clip(frame.depth/12, 0, 1)*255), cv2.COLORMAP_TURBO)[:, :, ::-1]
        canvas[480:, 426:853] = cv2.resize(depth_color, (427, 240))
        canvas[:264, 853:] = cv2.resize(images['map'], (427, 264), interpolation=cv2.INTER_NEAREST)
        canvas[:264,853:]=self.spatial_image(state,images,sim,427,264)
        title='GO2 / SIMULATION LAB'
        if sim.module=='fusion':
            title='01 / PERCEPTION FUSION'
            canvas[:480,:853]=cv2.resize(images['fusion'],(853,480))
            canvas[480:,:426]=cv2.resize(images['overview'],(426,240))
        elif sim.module=='mapping':
            title='02 / ENVIRONMENT MODELING'
            canvas[:480,:853]=self.spatial_image(state,images,sim,853,480)
            canvas[:264,853:]=20
            canvas[:240,853:]=cv2.resize(images['overview'],(427,240))
        lines = [title, state['scene'].upper(), f"Time: {state['time']:.1f}s", f"Robot travel: {state['robot']['distance']:.2f}m", f"Moving actors: {state['actor_count']}", f"Tracks: {len(state['tracks'])}", f"Fused observations: {state['fused']}", f"Lidar points: {state['point_count']}", 'RGB + DEPTH + LIDAR', state.get('engine','MuJoCo')]
        if sim.module=='mapping':
            lines[6]=f"Scene events: {sim.history.total_events}"
        for i, line in enumerate(lines):
            cv2.putText(canvas, line, (870, 310+i*35), cv2.FONT_HERSHEY_SIMPLEX, .54, (215, 228, 233), 1, cv2.LINE_AA)
        self.video.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        rank=(state['fused'],sum(tr['observed'] for tr in state['tracks']),-sum(not tr['observed'] for tr in state['tracks']),min(self.frames,20))
        if rank>self.preview_rank:
            cv2.imwrite(str(self.directory / 'preview.jpg'), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            self.preview_rank=rank
        if self.frames % 50 == 0:
            extra=dict(sensor_timestamps_json=json.dumps(frame.timestamps))
            if frame.raw_depth is not None:extra.update(raw_depth_m=frame.raw_depth,raw_depth_K=frame.raw_depth_K)
            np.savez_compressed(self.directory / 'sensors_latest.npz', rgb=frame.rgb, depth_m=frame.depth, points_world=frame.points, K=frame.K, camera_origin=frame.camera_origin, optical_to_world=frame.camera_rotation,lidar_origin=frame.lidar_origin,lidar_to_world=frame.lidar_rotation, simulation_time=frame.time,**extra)
        self.frames += 1; self.last = state

    def close(self, sim, error=None):
        self.video.release(); self.log.close()
        for stream in self.extra_logs.values():
            stream.close()
        if sim.module!='fusion':
            np.save(self.directory / 'occupancy.npy', sim.mapping.occupancy())
            cv2.imwrite(str(self.directory / 'map.png'), cv2.cvtColor(sim.mapping.image(), cv2.COLOR_RGB2BGR))
        summary = dict(environment=sim.environment['id'] if sim.environment else 'combined',scene=sim.scene, module=sim.module, simulation_seconds=sim.data.time, recorded_frames=self.frames, metrics=sim.metrics(),scene_events=sim.history.total_events,observed_map_cells=int(sim.mapping.observed.sum()), error=error, map_bounds=sim.mapping.bounds, map_resolution=sim.mapping.resolution,physical_sensor_calibration='not_verified')
        summary.update(engine=sim.engine,scene_provenance=sim.layout['provenance'],scene_sha256=sim.layout['sha256'])
        summary['separation']=sim.separation.status()
        (self.directory/'sensor_comparison.json').write_text(json.dumps(sensor_comparison(sim.cfg,ROOT,self.last),ensure_ascii=False,indent=2))
        if hasattr(sim,'log_path'):
            shutil.copyfile(sim.log_path,self.directory/'gazebo.log')
        (self.directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        title=sim.environment['short_title'] if sim.environment else 'Go2 综合开发演示'
        report=f'# {title} — 单次运行记录\n\n场景：{sim.scene}；仿真时间：{sim.data.time:.1f} s；录制帧数：{self.frames}。\n\n'
        report+=f'最大同时观测跟踪数：{sim.max_tracks}；累计融合观测：{sim.fused_total}；地图观测格数：{sim.mapping.observed.sum()}；时序事件：{sim.history.total_events}。\n\n'
        report+='[演示录像](demo.mp4) · [预览图](preview.jpg) · [运行指标](summary.json)\n\n'
        report+=f'仿真引擎：{summary["engine"]}。场地来源：{sim.layout["provenance"]["status"]}。\n\n'
        report+='[虚实传感器参数对照](sensor_comparison.json) · [场地配置及资料来源](scene_layout.json)\n\n'
        report+='实机型号已确认为 D435i 与 MID360；安装外参、扫描近似和真实场地尺寸仍待核验。\n'
        if error:
            report+=f'\n运行错误：{error}\n'
        (self.directory/'run_report.md').write_text(report)
        return self.directory
