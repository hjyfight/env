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

class Shared:
    def __init__(self, environment=None):
        self.lock = threading.Lock()
        self.environment=environment
        self.state = dict(status='starting', message='正在载入 Go2 物理模型与行走策略',environment=environment)
        self.images = {}
        self.runtime_config = None
        self.commands = queue.Queue()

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
                html=(ROOT/'web/index.html').read_text()
                config=json.dumps(shared.environment,ensure_ascii=False).replace('<','\\u003c')
                html=html.replace('window.GO2_ENV = null;',f'window.GO2_ENV = {config};')
                html=html.replace('window.GO2_SCENES = {};','window.GO2_SCENES = '+json.dumps(SCENES,ensure_ascii=False).replace('<','\\u003c')+';')
                return self.reply(200, html.encode(), 'text/html; charset=utf-8')
            if path == '/api/environment':
                return self.reply(200,json.dumps(shared.environment,ensure_ascii=False).encode(),'application/json; charset=utf-8')
            if path == '/api/state':
                with shared.lock:
                    payload = json.dumps(shared.state, ensure_ascii=False, allow_nan=False).encode()
                return self.reply(200, payload, 'application/json; charset=utf-8')
            if path.startswith('/image/'):
                key=path.rsplit('/',1)[1].removesuffix('.jpg')
                with shared.lock:
                    data=shared.images.get(key)
                return self.reply(200 if data else 503, data or b'Loading', 'image/jpeg' if data else 'text/plain')
            self.reply(404, b'Not found', 'text/plain')

        def do_POST(self):
            # Reject cross-origin/browser-form requests; API is a localhost-only control panel.
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                return self.reply(403, b'Invalid origin', 'text/plain')
            if self.path != '/api/control' or self.headers.get_content_type() != 'application/json':
                return self.reply(400,b'Expected JSON control request','text/plain')
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0 < length < 4096:
                    raise ValueError('Invalid request size')
                cmd=json.loads(self.rfile.read(length))
                if not isinstance(cmd,dict) or cmd.get('action') not in ['pause','resume','reset','scene','record','view']:
                    raise ValueError('Unknown action')
                if cmd['action']=='scene' and (cmd.get('scene') not in SCENES or cmd.get('module','all') not in ['all','fusion','mapping']):
                    raise ValueError('Invalid scene or module')
                if shared.environment:
                    required=shared.environment['module']
                    if cmd.get('module',required)!=required:
                        return self.reply(409,b'This validation environment has a fixed module','text/plain')
                    if cmd['action']=='scene':
                        if cmd['scene'] not in shared.environment['scenes']:
                            raise ValueError('Scene is not configured for this environment')
                        cmd['module']=required
                shared.commands.put(cmd)
                self.reply(202,b'{"accepted":true}','application/json')
            except (ValueError,TypeError,json.JSONDecodeError) as exc:
                self.reply(400,json.dumps({'error':str(exc)}).encode(),'application/json')
    return Handler

def parse_args(argv=None):
    p=argparse.ArgumentParser(description='Go2 基础仿真验证平台 V0.5')
    p.add_argument('--environment',choices=['fusion','modeling'],help='Independent validation environment')
    p.add_argument('--scene',choices=SCENES)
    p.add_argument('--module',choices=['all','fusion','mapping'])
    p.add_argument('--config',type=Path)
    p.add_argument('--scene-dir',type=Path,help='Directory containing scene JSON files')
    p.add_argument('--port',type=int)
    p.add_argument('--no-server',action='store_true')
    p.add_argument('--duration',type=float,default=0,help='Simulation duration; 0 runs until stopped')
    p.add_argument('--fast',action='store_true',help='Run without real-time pacing')
    p.add_argument('--record',action='store_true')
    p.add_argument('--output',type=Path,help='New directory for recording')
    args=p.parse_args(argv)
    args.profile=load_environment(args.environment) if args.environment else None
    if args.profile:
        if args.module and args.module!=args.profile['module']:
            p.error('--module cannot change a named validation environment')
        args.module=args.profile['module']
        args.scene=args.scene or args.profile['default_scene']
        args.port=args.port or args.profile['port']
    else:
        args.module=args.module or 'all';args.scene=args.scene or 'perimeter';args.port=args.port or 8872
    args.config=args.config or ROOT/'configs/sensors.yaml'
    return args

def main():
    args=parse_args()
    if args.duration < 0:
        raise SystemExit('--duration must be non-negative')
    if args.output and not args.record:
        raise SystemExit('--output requires --record')
    shared=Shared(args.profile);server=None;sim=None;recorder=None
    stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:stop.set())
    error=None;paused=False;follow=False;seq=0;last_output=None;wall_start=time.monotonic();initial_scene_time=0.;paused_total=0.
    try:
        if not args.no_server:
            server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(shared))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            title=args.profile['short_title'] if args.profile else 'Go2 开发总览'
            print(f'{title}：http://127.0.0.1:{args.port}',flush=True)
        sim=Simulation(args.scene,args.module,args.config,environment=args.profile,scene_directory=args.scene_dir)
        shared.runtime_config=sim.cfg
        if args.record:
            recorder=Recorder(sim,args.output);print(f'录制目录：{recorder.directory}',flush=True)
        wall_start=time.monotonic();last_frame_wall=wall_start
        while not stop.is_set():
            tick_start=time.monotonic()
            while not shared.commands.empty():
                cmd=shared.commands.get_nowait();action=cmd['action']
                if action in ('pause','resume'):
                    paused=action=='pause'
                elif action in ('scene','reset'):
                    if recorder:
                        last_output=str(recorder.close(sim));recorder=None
                    scene=cmd.get('scene',sim.scene);module=cmd.get('module',sim.module)
                    with shared.lock:
                        shared.state=dict(status='starting',message='正在切换场景',environment=args.profile)
                    sim.close();sim=None
                    sim=Simulation(scene,module,args.config,environment=args.profile,scene_directory=args.scene_dir)
                    shared.runtime_config=sim.cfg
                    paused=False;wall_start=time.monotonic();initial_scene_time=0.;paused_total=0.
                elif action=='record':
                    if recorder:
                        last_output=str(recorder.close(sim));recorder=None
                    else:
                        recorder=Recorder(sim)
                elif action=='view':
                    follow=not follow
            if paused:
                with shared.lock:
                    shared.state.update(status='paused',recording=recorder is not None,last_output=last_output)
                pause_start=time.monotonic()
                stop.wait(.1)
                paused_total+=time.monotonic()-pause_start
                last_frame_wall=time.monotonic()
                continue
            if follow:
                sim.sensors.view.lookat[:]=sim.data.qpos[:3]
                sim.sensors.view.distance=5.5;sim.sensors.view.elevation=-27
            else:
                sim.sensors.view.lookat[:]=[0,0,.3]
                sim.sensors.view.distance=18;sim.sensors.view.elevation=-62
            frame,state,images=sim.tick()
            images['depth']=cv2.applyColorMap(np.uint8(np.clip(frame.depth/12,0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1]
            images['depth'][frame.depth==0]=[15,22,30]
            encoded={k:cv2.imencode('.jpg',cv2.cvtColor(v,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,86])[1].tobytes() for k,v in images.items()}
            if recorder:
                recorder.write(frame,state,images,sim)
            seq+=1;now=time.monotonic()
            state.update(status='running',seq=seq,recording=recorder is not None,output=str(recorder.directory) if recorder else None,last_output=last_output)
            last_frame_wall=now
            with shared.lock:
                shared.state=state;shared.images=encoded
            if args.duration and frame.time+1e-7>=args.duration:
                break
            if not args.fast:
                stop.wait(max(0,1/sim.cfg['simulation']['sensor_hz']-(time.monotonic()-tick_start)))
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        with shared.lock:
            shared.state=dict(status='error',message=error)
        raise
    finally:
        if recorder and sim:
            output=recorder.close(sim,error);print(f'已保存：{output}',flush=True)
        if sim:
            print(json.dumps(sim.metrics(),ensure_ascii=False),flush=True);sim.close()
        if server:
            server.shutdown();server.server_close()

if __name__=='__main__':
    main()
