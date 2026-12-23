"""Exercise both dedicated HTTP workbenches, six profiles, controls and evaluation exports."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
PORTS={'fusion':18991,'modeling':18992}


def get(env,path='/api/state'):
    with urllib.request.urlopen(f'http://127.0.0.1:{PORTS[env]}{path}',timeout=5) as r:return r.read()


def state(env):return json.loads(get(env))


def control(env,action,**extra):
    req=urllib.request.Request(f'http://127.0.0.1:{PORTS[env]}/api/control',
        data=json.dumps(dict(action=action,**extra)).encode(),headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=5) as r:assert r.status==202


def wait(env,predicate,timeout=60):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            s=state(env)
            if s.get('status')=='error':raise AssertionError(s.get('message'))
            if predicate(s):return s
        except (urllib.error.URLError,ConnectionError):pass
        time.sleep(.15)
    raise AssertionError(f'Timeout waiting for {env}')


def check_running():
    outputs={};profiles={}
    for env in PORTS:
        wait(env,lambda s:s.get('seq',0)>=3)
        html=get(env,'/').decode()
        assert f'src="/{env}.js"' in html
        for asset in ['/workbench.css','/workbench.js',f'/{env}.js']:assert get(env,asset)
        other='relocate_obstacle' if env=='fusion' else 'fusion_config'
        try:control(env,other);raise AssertionError('Exclusive control accepted by wrong environment')
        except urllib.error.HTTPError as exc:assert exc.code==409
    control('fusion','pause');frozen=wait('fusion',lambda s:s['status']=='paused')['time']
    before=state('modeling')['time'];wait('modeling',lambda s:s.get('time',0)>before+.2)
    assert state('fusion')['time']==frozen
    control('fusion','resume')
    for env in PORTS:
        profiles[env]={}
        env_scenes=json.loads((ROOT/'environments'/env/'environment.json').read_text())['scenes']
        for scene in env_scenes:
            control(env,'scene',scene=scene)
            s=wait(env,lambda s:s.get('scene')==scene and s.get('time',0)>.3)
            assert s['scenario_profile']['environment']==env
            profiles[env][scene]=s['scene_layout']['sha256']
            assert (s['fusion_eval'] is not None)==(env=='fusion')
            assert (s['modeling_eval'] is not None)==(env=='modeling')
            if env=='fusion':assert get(env,'/image/fusion_compare.jpg')
        if env=='fusion':
            control(env,'fusion_config',perception_mode='rgb_only',degradations={'low_light':True})
            s=wait(env,lambda s:(s.get('fusion_eval') or {}).get('config',{}).get('perception_mode')=='rgb_only')
            assert s['fusion_eval']['config']['degradations']['low_light']
            control(env,'fusion_config',perception_mode='fusion')
            wait(env,lambda s:(s.get('fusion_eval') or {}).get('config',{}).get('perception_mode')=='fusion')
        else:
            before=state(env)['movable_obstacles'][0]['active_state_index']
            control(env,'relocate_obstacle')
            wait(env,lambda s:s.get('movable_obstacles',[{}])[0].get('active_state_index')!=before)
        control(env,'record');first=wait(env,lambda s:s.get('recording'))
        wait(env,lambda s:s.get('time',0)>first['time']+.3)
        control(env,'record');s=wait(env,lambda s:not s.get('recording') and s.get('last_output'))
        directory=Path(s['last_output'])
        for artifact in s['environment']['required_artifacts']:assert (directory/artifact).is_file(),artifact
        outputs[env]=str(directory)
    assert len(set(v for scenes in profiles.values() for v in scenes.values()))==8
    return dict(status='passed',checks=['dedicated pages and assets','exclusive controls','independent pause',
        'six distinct scenario profiles','fusion dark-light mode switch','modeling obstacle shift','evaluation exports'],
        profiles=profiles,recordings=outputs)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--engine',choices=['mujoco','gazebo'],default='mujoco')
    parser.add_argument('--existing',action='store_true',help='Check servers already running on ports 18991/18992')
    args=parser.parse_args();children=[]
    try:
        if not args.existing:
            for env,port in PORTS.items():
                with socket.socket() as probe:probe.bind(('127.0.0.1',port))
                children.append(subprocess.Popen(['bash','run_demo.sh','--environment',env,'--engine',args.engine,'--port',str(port)],cwd=ROOT))
        result=check_running();result['engine']=args.engine
        output=ROOT/'outputs/workbench_interface_check.json';output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
    finally:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()


if __name__=='__main__':main()
