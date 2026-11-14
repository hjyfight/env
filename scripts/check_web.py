"""Exercise the localhost HTTP API using an isolated simulator process."""
from pathlib import Path
import json
import subprocess
import socket
import time
import urllib.request
import urllib.error
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8873'

def get(path):
    with urllib.request.urlopen(BASE+path,timeout=5) as r:return r.read()

def state():return json.loads(get('/api/state'))

def command(data):
    req=urllib.request.Request(BASE+'/api/control',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=5) as r:assert r.status==202

def wait_for(predicate):
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        try:
            s=state()
            if predicate(s):return s
        except (urllib.error.URLError,ConnectionError):pass
        time.sleep(.1)
    raise AssertionError('Timed out waiting for HTTP simulation state')

def main():
    # Never send control commands to a pre-existing service on the test port.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',8873))
    p=subprocess.Popen(['bash','run_demo.sh','--port','8873'],cwd=ROOT)
    try:
        wait_for(lambda s:s.get('seq',0)>2)
        assert 'Go2 仿真实验室' in get('/').decode()
        rgb=cv2.imdecode(np.frombuffer(get('/image/fusion.jpg'),np.uint8),cv2.IMREAD_COLOR)
        assert rgb.shape==(360,640,3)
        command({'action':'pause'})
        paused=wait_for(lambda s:s['status']=='paused');time.sleep(.3)
        assert state()['time']==paused['time']
        command({'action':'resume'})
        wait_for(lambda s:s['status']=='running' and s['time']>paused['time'])
        for scene,module in [('warehouse','fusion'),('hall','mapping')]:
            command(dict(action='scene',scene=scene,module=module))
            current=wait_for(lambda s:s.get('scene')==scene and s.get('time',0)>.4)
            assert current['module']==module
            assert current['map']['observed_cells']==0 if module=='fusion' else current['map']['observed_cells']>0
        command({'action':'record'})
        start=wait_for(lambda s:s.get('recording',False))
        wait_for(lambda s:s.get('time',0)>start['time']+.6)
        command({'action':'record'})
        saved=wait_for(lambda s:not s.get('recording') and s.get('last_output'))
        summary=json.loads((Path(saved['last_output'])/'summary.json').read_text())
        assert summary['recorded_frames']>=6
        command({'action':'reset'})
        wait_for(lambda s:s.get('time',100)<.5)
        try:
            command(dict(action='scene',scene='invalid'))
            raise AssertionError('Invalid scene accepted')
        except urllib.error.HTTPError as exc:
            assert exc.code==400
        result=dict(status='passed',checks=['page','image','pause','resume','scene_switch','fusion_mode','mapping_mode','record_save','reset','invalid_input'],port=8873,recording=saved['last_output'])
        (ROOT/'outputs/web_interface_check.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    finally:
        p.terminate();p.wait(timeout=15)

if __name__=='__main__':
    main()
