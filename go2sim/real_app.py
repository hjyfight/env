"""Independent real-input lifecycle, deliberately separate from Simulation/RosBridge."""
import json
import os
import signal
import threading
import time
from http.server import ThreadingHTTPServer
import cv2
import yaml
from .app import Shared, make_handler
from .world import ROOT
from .real_ros import RealInput
from .real_session import RealSession
from .real_recording import RealRecorder


def load_config(path):
    cfg=yaml.safe_load(path.read_text())
    required=['topics','depth_scale','freshness_seconds','sync_tolerance_seconds','buffer_seconds','display_hz','max_cloud_points','map','detector']
    if not isinstance(cfg,dict) or any(key not in cfg for key in required):raise ValueError('Incomplete real sensor config')
    for key in ('depth_scale','freshness_seconds','sync_tolerance_seconds','buffer_seconds','display_hz','max_cloud_points'):
        if not isinstance(cfg[key],(int,float)) or cfg[key]<=0:raise ValueError(f'Invalid real sensor config: {key}')
    if cfg['map']['resolution']<=0 or cfg['map']['retain_seconds']<=0 or cfg['map']['max_voxels']<=0:
        raise ValueError('Invalid rolling map config')
    return cfg


def run(args):
    if args.real_dual:
        from .real_panels import run_shared
        return run_shared(args)
    if os.environ.get('ROS_LOCALHOST_ONLY')=='1':
        raise SystemExit('实机数据模式需要 ROS_LOCALHOST_ONLY=0，请使用 bash run_real.sh')
    if os.environ.get('ROS_DOMAIN_ID','0')!='0':
        raise SystemExit('当前 Go2 位于 DDS 域 0；请使用已有 go2env.sh 网络配置')
    cfg=load_config(args.real_config); shared=Shared(args.profile)
    shared.state=dict(source='real',status='starting',message='正在订阅实机传感器',environment=args.profile)
    stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
    server=None; source=None; session=None; recorder=None; last_output=None; error=None; follow=True
    try:
        if not args.no_server:
            server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(shared))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            print(f"{args.profile['short_title']}：http://127.0.0.1:{args.port}",flush=True)
        source=RealInput(cfg); session=RealSession(source,cfg,args.profile,render=not args.no_model_view)
        if args.record:recorder=RealRecorder(args.profile,cfg,args.output); print(f'录制目录：{recorder.directory}',flush=True)
        start=time.monotonic(); last=time.monotonic()
        while not stop.is_set():
            tick=time.monotonic()
            while not shared.commands.empty():
                command=shared.commands.get_nowait()
                if command['action']=='reset':session.reset()
                elif command['action']=='view':follow=not follow
                elif command['action']=='record':
                    if recorder:last_output=str(recorder.close()); recorder=None
                    else:recorder=RealRecorder(args.profile,cfg)
            state,images,arrays=session.snapshot(follow)
            state.update(recording=recorder is not None,output=str(recorder.directory) if recorder else None,
                         last_output=last_output,ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID','0')),
                         wall_fps=round(1/max(.001,time.monotonic()-last),1))
            last=time.monotonic()
            encoded={key:cv2.imencode('.jpg',cv2.cvtColor(value,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
                     for key,value in images.items()}
            if recorder:recorder.write(state,images,arrays)
            with shared.lock:shared.state=state;shared.images=encoded;shared.runtime_config=cfg
            if state['seq']%60==0:
                print(json.dumps(dict(t=state['time'],readiness=state['readiness'],sync=state['sync']),ensure_ascii=False),flush=True)
            if args.duration and time.monotonic()-start>=args.duration:break
            stop.wait(max(0,1/cfg['display_hz']-(time.monotonic()-tick)))
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        with shared.lock:shared.state=dict(source='real',status='error',message=error,environment=args.profile)
        raise
    finally:
        if recorder:print(f'已保存：{recorder.close(error)}',flush=True)
        if session:session.close()
        if source:source.close()
        if server:server.shutdown();server.server_close()
