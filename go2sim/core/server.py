"""Shared localhost HTTP dashboard server and main simulation runner."""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2
import numpy as np
from .simulation import Simulation
from .world import ROOT, SCENES
from .recording import Recorder
from .environments import load_environment
from ..fusion_env.degradation import PERCEPTION_MODES, DEGRADATION_KEYS


class Shared:
    def __init__(self, environment=None):
        self.lock = threading.Lock()
        self.environment = environment
        self.state = dict(status='starting', message='正在载入 Go2 物理模型与行走策略', environment=environment)
        self.images = {}
        self.runtime_config = None
        self.commands = queue.Queue()


def _select_ui_template(environment):
    if not environment:
        return 'index.html'
    if environment.get('source') == 'real':
        return 'real.html'
    template = environment.get('ui_template')
    if template:
        return template
    if environment.get('id') == 'fusion':
        return 'fusion.html'
    if environment.get('id') == 'modeling':
        return 'modeling.html'
    return 'index.html'


def make_handler(shared):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data, mime):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/':
                template = _select_ui_template(shared.environment)
                html = (ROOT / 'web' / template).read_text(encoding='utf-8')
                config = json.dumps(shared.environment, ensure_ascii=False).replace('<', '\\u003c')
                html = html.replace('window.GO2_ENV = null;', f'window.GO2_ENV = {config};')
                html = html.replace('window.GO2_SCENES = {};', 'window.GO2_SCENES = ' + json.dumps(SCENES, ensure_ascii=False).replace('<', '\\u003c') + ';')
                return self.reply(200, html.encode(), 'text/html; charset=utf-8')
            if path == '/api/environment':
                return self.reply(200, json.dumps(shared.environment, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
            if path in ('/sensors', '/api/sensors') or path.startswith('/sensor-records/'):
                if shared.environment and shared.environment.get('id') == 'modeling':
                    return self.reply(404, b'Sensor comparison is not enabled for the modeling environment', 'text/plain')
            if path == '/sensors':
                return self.reply(200, (ROOT / 'web/sensors.html').read_bytes(), 'text/html; charset=utf-8')
            if path in ('/workbench.css', '/workbench.js', '/fusion.js', '/modeling.js'):
                mime = 'text/css' if path.endswith('.css') else 'text/javascript'
                return self.reply(200, (ROOT / 'web' / path[1:]).read_bytes(), mime + '; charset=utf-8')
            if path == '/api/sensors':
                from .sensor_manifest import sensor_manifest
                with shared.lock:
                    state = shared.state.copy()
                    config = shared.runtime_config
                try:
                    payload = sensor_manifest(state, config)
                    return self.reply(200, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')
                except (OSError, ValueError, KeyError) as exc:
                    return self.reply(503, json.dumps({'error': str(exc)}, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
            if path.startswith('/sensor-records/'):
                import yaml
                from .sensor_manifest import record_files
                files = record_files(yaml.safe_load((ROOT / 'configs/sensors_gazebo.yaml').read_text(encoding='utf-8')))
                record = files.get(path.removeprefix('/sensor-records/'))
                if not record:
                    return self.reply(404, b'Unknown sensor record', 'text/plain')
                return self.reply(200, record['path'].read_bytes(), record['mime'])
            if path == '/api/state':
                with shared.lock:
                    payload = json.dumps(shared.state, ensure_ascii=False, allow_nan=False).encode()
                return self.reply(200, payload, 'application/json; charset=utf-8')
            if path.startswith('/image/'):
                key = path.rsplit('/', 1)[1].removesuffix('.jpg')
                with shared.lock:
                    data = shared.images.get(key)
                return self.reply(200 if data else 503, data or b'Loading', 'image/jpeg' if data else 'text/plain')
            self.reply(404, b'Not found', 'text/plain')

        def do_POST(self):
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                return self.reply(403, b'Invalid origin', 'text/plain')
            if self.path != '/api/control' or self.headers.get_content_type() != 'application/json':
                return self.reply(400, b'Expected JSON control request', 'text/plain')
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length < 4096:
                    raise ValueError('Invalid request size')
                cmd = json.loads(self.rfile.read(length))
                allowed = ['pause', 'resume', 'reset', 'scene', 'record', 'view', 'fusion_config', 'relocate_obstacle']
                if not isinstance(cmd, dict) or cmd.get('action') not in allowed:
                    raise ValueError('Unknown action')
                if cmd['action'] == 'scene' and (cmd.get('scene') not in SCENES or cmd.get('module', 'all') not in ['all', 'fusion', 'mapping']):
                    raise ValueError('Invalid scene or module')
                if cmd['action'] == 'fusion_config':
                    if 'perception_mode' in cmd and cmd['perception_mode'] not in PERCEPTION_MODES:
                        raise ValueError('Invalid perception_mode')
                    degs = cmd.get('degradations', {})
                    if not isinstance(degs, dict) or any(k not in DEGRADATION_KEYS or not isinstance(v, bool) for k, v in degs.items()):
                        raise ValueError('Invalid degradation keys')
                if shared.environment:
                    if shared.environment.get('source') == 'real' and cmd['action'] not in ('reset', 'record', 'view'):
                        return self.reply(409, b'Real input only supports local reset, recording and view controls', 'text/plain')
                    required = shared.environment['module']
                    if cmd['action'] == 'fusion_config' and required != 'fusion':
                        return self.reply(409, b'Fusion mode/degradation controls belong only to the fusion environment', 'text/plain')
                    if cmd['action'] == 'relocate_obstacle' and required != 'mapping':
                        return self.reply(409, b'Movable obstacle relocation controls belong only to the modeling environment', 'text/plain')
                    if cmd.get('module', required) != required:
                        return self.reply(409, b'This validation environment has a fixed module', 'text/plain')
                    if cmd['action'] == 'scene':
                        if cmd['scene'] not in shared.environment['scenes']:
                            raise ValueError('Scene is not configured for this environment')
                        cmd['module'] = required
                shared.commands.put(cmd)
                self.reply(202, b'{"accepted":true}', 'application/json')
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.reply(400, json.dumps({'error': str(exc)}).encode(), 'application/json')

    return Handler


def parse_args(argv=None, fixed_environment=None):
    p = argparse.ArgumentParser(description='Go2 统一底座双验证环境仿真平台')
    p.add_argument('--environment', choices=['fusion', 'modeling'], default=fixed_environment, help='Independent validation environment')
    p.add_argument('--source', choices=['simulation', 'real'], default='simulation')
    p.add_argument('--real-config', type=Path, default=ROOT / 'configs/real_go2.yaml')
    p.add_argument('--real-dual', action='store_true', help='Two real panels sharing one read-only DDS receiver')
    p.add_argument('--no-model-view', action='store_true', help='Skip passive real Go2 rendering')
    p.add_argument('--scene', choices=SCENES)
    p.add_argument('--module', choices=['all', 'fusion', 'mapping'])
    p.add_argument('--config', type=Path)
    p.add_argument('--engine', choices=['gazebo', 'mujoco'])
    p.add_argument('--scene-dir', type=Path, help='Directory containing measured scene JSON files')
    p.add_argument('--port', type=int)
    p.add_argument('--no-server', action='store_true')
    p.add_argument('--duration', type=float, default=0, help='Simulation seconds; 0 runs until stopped')
    p.add_argument('--fast', action='store_true', help='Run without real-time pacing')
    p.add_argument('--record', action='store_true')
    p.add_argument('--output', type=Path, help='New directory for recording')
    p.add_argument('--ros', action='store_true', help='Publish ROS 2 standard messages')
    args = p.parse_args(argv)
    if fixed_environment and args.environment != fixed_environment:
        p.error(f'This dedicated entry point is fixed to --environment {fixed_environment}')
    if args.source == 'real':
        if args.real_dual and (args.environment or args.module or args.port):
            p.error('--real-dual uses the two fixed real profiles and ports')
        if args.ros:
            p.error('--source real subscribes to hardware data; --ros is for simulation output')
        if args.scene or args.config or args.fast or args.engine or args.scene_dir:
            p.error('Real input does not use virtual scenes, simulation sensor config or --fast')
        name = args.environment or ('modeling' if args.module == 'mapping' else 'fusion')
        if args.module and args.module != ('mapping' if name == 'modeling' else 'fusion'):
            p.error('Real environment module is fixed')
        args.profile = dict(
            id='real_' + name, source='real', module='mapping' if name == 'modeling' else 'fusion',
            short_title='Go2 实机' + ('感知' if name == 'fusion' else '建模'),
            title='实机传感器与感知' if name == 'fusion' else '实机环境与状态同步',
            port=8991 if name == 'fusion' else 8992, ros_domain_id=0, output_root='outputs/real/' + name,
        )
        args.environment = name
        args.module = args.profile['module']
        args.port = args.port or args.profile['port']
        return args
    if args.real_dual:
        p.error('--real-dual requires --source real')
    args.profile = load_environment(args.environment) if args.environment else None
    if args.profile:
        if args.module and args.module != args.profile['module']:
            p.error('--module cannot change a named validation environment')
        args.module = args.profile['module']
        args.scene = args.scene or args.profile['default_scene']
        args.port = args.port or args.profile['port']
    else:
        args.module = args.module or 'all'
        args.scene = args.scene or 'perimeter'
        args.port = args.port or 8872
    args.engine = args.engine or (args.profile.get('engine', 'gazebo') if args.profile else 'gazebo')
    args.config = args.config or ROOT / ('configs/sensors.yaml' if args.engine == 'mujoco' else (args.profile['sensor_config'] if args.profile else 'configs/sensors_gazebo.yaml'))
    if args.profile:
        args.profile = dict(args.profile, engine=args.engine)
    return args


def run_app(argv=None, fixed_environment=None):
    args = parse_args(argv, fixed_environment=fixed_environment)
    if args.duration < 0:
        raise SystemExit('--duration must be non-negative')
    if args.output and not args.record:
        raise SystemExit('--output requires --record')
    if args.source == 'real':
        from ..real_app import run
        return run(args)
    shared = Shared(args.profile)
    server = None
    sim = None
    recorder = None
    bridge = None
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    error = None
    paused = False
    follow = False
    seq = 0
    last_output = None
    wall_start = time.monotonic()
    initial_scene_time = 0.
    paused_total = 0.
    active_fusion_cfg = None
    try:
        if not args.no_server:
            server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(shared))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            title = args.profile['short_title'] if args.profile else 'Go2 开发总览'
            print(f'{title}：http://127.0.0.1:{args.port}', flush=True)
        if args.ros:
            if args.profile:
                os.environ['ROS_DOMAIN_ID'] = str(args.profile['ros_domain_id'])
                os.environ['ROS_LOG_DIR'] = str(ROOT / args.profile['output_root'] / 'ros_logs')
            from .ros_bridge import RosBridge
            bridge = RosBridge()
        if args.engine == 'gazebo':
            from .gazebo_session import GazeboSession
            simulator = GazeboSession
        else:
            simulator = Simulation
        sim = simulator(args.scene, args.module, args.config, environment=args.profile, scene_directory=args.scene_dir)
        shared.runtime_config = sim.cfg
        if args.record:
            recorder = Recorder(sim, args.output)
            print(f'录制目录：{recorder.directory}', flush=True)
        wall_start = time.monotonic()
        last_frame_wall = wall_start
        while not stop.is_set():
            tick_start = time.monotonic()
            while not shared.commands.empty():
                cmd = shared.commands.get_nowait()
                action = cmd['action']
                if action in ('pause', 'resume'):
                    paused = action == 'pause'
                    if hasattr(sim, 'set_paused'):
                        sim.set_paused(paused)
                elif action in ('scene', 'reset'):
                    if recorder:
                        last_output = str(recorder.close(sim))
                        recorder = None
                    scene = cmd.get('scene', sim.scene)
                    module = cmd.get('module', sim.module)
                    with shared.lock:
                        shared.state = dict(status='starting', message='正在切换场景', environment=args.profile)
                    sim.close()
                    sim = None
                    sim = simulator(scene, module, args.config, environment=args.profile, scene_directory=args.scene_dir)
                    if active_fusion_cfg and sim.fusion_pipeline is not None:
                        sim.configure_fusion(active_fusion_cfg)
                    shared.runtime_config = sim.cfg
                    paused = False
                    wall_start = time.monotonic()
                    initial_scene_time = 0.
                    paused_total = 0.
                elif action == 'record':
                    if recorder:
                        last_output = str(recorder.close(sim))
                        recorder = None
                    else:
                        recorder = Recorder(sim)
                elif action == 'view':
                    follow = not follow
                elif action == 'fusion_config':
                    active_fusion_cfg = sim.configure_fusion(cmd)
                elif action == 'relocate_obstacle':
                    sim.trigger_movable_shift()
            if paused:
                with shared.lock:
                    shared.state.update(status='paused', recording=recorder is not None, last_output=last_output)
                pause_start = time.monotonic()
                stop.wait(.1)
                paused_total += time.monotonic() - pause_start
                last_frame_wall = time.monotonic()
                continue
            if hasattr(sim, 'set_follow'):
                sim.set_follow(follow)
            elif follow:
                sim.sensors.view.lookat[:] = sim.data.qpos[:3]
                sim.sensors.view.distance = 5.5
                sim.sensors.view.elevation = -27
            else:
                bounds = sim.layout['bounds_m']
                span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])
                sim.sensors.view.lookat[:] = [0, 0, .3]
                sim.sensors.view.distance = max(18.0, span * 0.95)
                sim.sensors.view.elevation = -62
            frame, state, images = sim.tick()
            if bridge:
                bridge.send(frame, state, sim)
            images['depth'] = cv2.applyColorMap(np.uint8(np.clip(frame.depth / 12, 0, 1) * 255), cv2.COLORMAP_TURBO)[:, :, ::-1]
            images['depth'][frame.depth == 0] = [15, 22, 30]
            encoded = {k: cv2.imencode('.jpg', cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes() for k, v in images.items()}
            if recorder:
                recorder.write(frame, state, images, sim)
            seq += 1
            now = time.monotonic()
            state.update(
                status='running', seq=seq, recording=recorder is not None,
                output=str(recorder.directory) if recorder else None, last_output=last_output,
                ros=args.ros, ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID', '42')),
                wall_fps=round(1 / max(.001, now - last_frame_wall), 1),
                real_time_factor=round((frame.time - initial_scene_time) / max(.001, now - wall_start - paused_total), 2),
            )
            last_frame_wall = now
            with shared.lock:
                shared.state = state
                shared.images = encoded
            if seq % 100 == 0:
                print(f't={frame.time:.1f}s distance={sim.distance:.2f}m tracks={len(state["tracks"])} fused={state["fused"]} RTF={state["real_time_factor"]}', flush=True)
            if args.duration and frame.time + 1e-7 >= args.duration:
                break
            if not args.fast:
                stop.wait(max(0, 1 / sim.cfg['simulation']['sensor_hz'] - (time.monotonic() - tick_start)))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        with shared.lock:
            shared.state = dict(status='error', message=error)
        raise
    finally:
        if recorder and sim:
            output = recorder.close(sim, error)
            print(f'已保存：{output}', flush=True)
        if sim:
            print(json.dumps(sim.metrics(), ensure_ascii=False), flush=True)
            sim.close()
        if bridge:
            bridge.close()
        if server:
            server.shutdown()
            server.server_close()
