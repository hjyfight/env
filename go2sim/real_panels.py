"""Two processing panels sharing a single passive DDS receiver."""
import json
import os
import signal
import threading
import time
from http.server import ThreadingHTTPServer
import cv2
from .app import Shared, make_handler, parse_args
from .real_app import load_config
from .real_ros import RealInput
from .real_session import RealSession
from .real_recording import RealRecorder


class RealPanel:
    def __init__(self, profile):
        self.profile=profile;self.shared=Shared(profile);self.session=None;self.recorder=None
        self.last_output=None;self.follow=True;self.last=time.monotonic()
        self.shared.state=dict(source='real',status='starting',message='正在订阅实机传感器',environment=profile)

    def tick(self, source_snapshot, cfg):
        self.shared.runtime_config=cfg
        while not self.shared.commands.empty():
            command=self.shared.commands.get_nowait()
            if command['action']=='reset':self.session.reset()
            elif command['action']=='view':self.follow=not self.follow
            elif command['action']=='record':
                if self.recorder:self.last_output=str(self.recorder.close());self.recorder=None
                else:self.recorder=RealRecorder(self.profile,cfg)
        state,images,arrays=self.session.snapshot(self.follow,source_snapshot)
        state.update(recording=self.recorder is not None,output=str(self.recorder.directory) if self.recorder else None,
                     last_output=self.last_output,ros_domain_id=0,input_shared=True,
                     wall_fps=round(1/max(.001,time.monotonic()-self.last),1))
        self.last=time.monotonic()
        encoded={key:cv2.imencode('.jpg',cv2.cvtColor(value,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
                 for key,value in images.items()}
        if self.recorder:self.recorder.write(state,images,arrays)
        with self.shared.lock:self.shared.state=state;self.shared.images=encoded
        if state['seq']%120==0:
            print(json.dumps(dict(environment=self.profile['id'],t=state['time'],readiness=state['readiness'],sync=state['sync']),ensure_ascii=False),flush=True)

    def close(self,error):
        if self.recorder:print(f'已保存：{self.recorder.close(error)}',flush=True)
        if self.session:self.session.close()


def run_shared(args):
    if os.environ.get('ROS_LOCALHOST_ONLY')=='1':raise SystemExit('实机数据模式需要 ROS_LOCALHOST_ONLY=0，请使用 bash run_real.sh')
    if os.environ.get('ROS_DOMAIN_ID','0')!='0':raise SystemExit('当前 Go2 位于 DDS 域 0；请使用已有 go2env.sh 网络配置')
    cfg=load_config(args.real_config)
    panels=[RealPanel(parse_args(['--source','real','--environment',name]).profile) for name in ('fusion','modeling')]
    servers=[];source=None;error=None;stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
    try:
        if not args.no_server:
            for panel in panels:
                server=ThreadingHTTPServer(('127.0.0.1',panel.profile['port']),make_handler(panel.shared));servers.append(server)
                threading.Thread(target=server.serve_forever,daemon=True).start()
                print(f"{panel.profile['short_title']}：http://127.0.0.1:{panel.profile['port']}",flush=True)
        source=RealInput(cfg)
        for panel in panels:
            panel.session=RealSession(source,cfg,panel.profile,render=not args.no_model_view)
            if args.record:
                directory=args.output/panel.profile['id'] if args.output else None
                panel.recorder=RealRecorder(panel.profile,cfg,directory);print(f'录制目录：{panel.recorder.directory}',flush=True)
        start=time.monotonic()
        while not stop.is_set():
            tick=time.monotonic();snapshot=source.buffer.freeze()
            for panel in panels:panel.tick(snapshot,cfg)
            if args.duration and time.monotonic()-start>=args.duration:break
            stop.wait(max(0,1/cfg['display_hz']-(time.monotonic()-tick)))
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        for panel in panels:
            with panel.shared.lock:panel.shared.state=dict(source='real',status='error',message=error,environment=panel.profile)
        raise
    finally:
        for panel in panels:panel.close(error)
        if source:source.close()
        for server in servers:server.shutdown();server.server_close()
