"""Check that both validation environments can run and be controlled independently."""
from pathlib import Path
import json
import socket
import subprocess
import time
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
PORTS={'fusion':18991,'modeling':18992}

def get(name,path='/api/state'):
    with urllib.request.urlopen(f'http://127.0.0.1:{PORTS[name]}{path}',timeout=4) as r:
        return r.read()

def state(name):return json.loads(get(name))

def command(name,action,**params):
    req=urllib.request.Request(f'http://127.0.0.1:{PORTS[name]}/api/control',data=json.dumps(dict(action=action,**params)).encode(),headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=4) as r:assert r.status==202

def wait_for(name,predicate):
    until=time.monotonic()+45
    while time.monotonic()<until:
        try:
            s=state(name)
            if s.get('status')=='error':raise AssertionError(s.get('message'))
            if predicate(s):return s
        except (urllib.error.URLError,ConnectionError):pass
        time.sleep(.1)
    raise AssertionError(f'Timeout waiting for {name}')

def main():
    processes=[];outputs={}
    for port in PORTS.values():
        with socket.socket() as probe:probe.bind(('127.0.0.1',port))
    try:
        for name,port in PORTS.items():
            processes.append(subprocess.Popen(['bash','run_demo.sh','--environment',name,'--port',str(port)],cwd=ROOT))
        for name in PORTS:
            s=wait_for(name,lambda s:s.get('seq',0)>3)
            assert s['environment']['id']==name
            html=get(name,'/').decode()
            assert 'window.GO2_ENV = {' in html and s['environment']['short_title'] in html
        command('fusion','pause')
        frozen=wait_for('fusion',lambda s:s['status']=='paused')
        before=state('modeling')['seq']
        wait_for('modeling',lambda s:s.get('seq',0)>before+1)
        assert state('fusion')['status']=='paused'
        command('fusion','resume')
        for name in PORTS:
            try:
                command(name,'scene',scene='perimeter',module='mapping' if name=='fusion' else 'fusion')
                raise AssertionError('Environment module boundary was not enforced')
            except urllib.error.HTTPError as exc:
                assert exc.code==409
            scene=state(name)['scene']
            wait_for(name,lambda s:s.get('seq',0)>5)
            s=state(name)
            assert s['module']==('fusion' if name=='fusion' else 'mapping')
            if name=='fusion':assert s['map']['observed_cells']==0 and s['changes'] is None
            else:assert s['map']['observed_cells']>0 and s['changes']['total_events']>0
            command(name,'record')
            first=wait_for(name,lambda s:s.get('recording'))
            wait_for(name,lambda s:s.get('seq',0)>first['seq']+3)
            command(name,'record')
            saved=wait_for(name,lambda s:not s.get('recording') and s.get('last_output'))
            path=Path(saved['last_output'])
            assert path.is_relative_to(ROOT/'outputs'/name)
            for filename in saved['environment']['required_artifacts']:
                assert (path/filename).exists(),filename
            outputs[name]=str(path)
        result=dict(status='passed',concurrent_environments=2,scenes_per_environment=1,checks=['distinct profiles/pages/ports','independent pause','fixed module boundary','separate output roots','required artifacts','single baseline scene'],recordings=outputs)
        (ROOT/'outputs/interface_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:p.wait(timeout=15)

if __name__=='__main__':main()
