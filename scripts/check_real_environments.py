"""Local HTTP validation of two passive real panels; no DDS/robot commands."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def get(base,path):
    with urlopen(base+path,timeout=8) as r:return r.read()


def post(base,action):
    request=Request(base+'/api/control',json.dumps(dict(action=action)).encode(),headers={'Content-Type':'application/json'})
    try:
        with urlopen(request,timeout=8) as r:return r.status
    except HTTPError as exc:return exc.code


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=6);parser.add_argument('--record',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/real/interface_check.json')
    args=parser.parse_args();states={};report={};samples={8991:[],8992:[]}
    end=time.monotonic()+args.seconds
    while time.monotonic()<end:
        for port in samples:
            state=json.loads(get(f'http://127.0.0.1:{port}','/api/state'));samples[port].append(state)
        time.sleep(.4)
    for port,items in samples.items():
        base=f'http://127.0.0.1:{port}';state=items[-1];states[port]=state
        assert all(state['readiness'][key] for key in ('rgb','depth','lidar','pose','joints')), f'Port {port}: inputs not live'
        assert all(s['age_seconds'] is None or s['age_seconds']>=0 for s in state['streams'].values())
        html=get(base,'/').decode();assert 'Go2 实机数据' in html and f'"id": "{state["environment"]["id"]}"' in html
        assert state['source']=='real' and state['control']['motion_publishers']==0
        assert post(base,'pause')==409 and post(base,'resume')==409
        image_info={}
        for key in ('rgb','fusion','depth','overview','map'):
            try:
                data=get(base,f'/image/{key}.jpg');image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                assert image is not None
                image_info[key]=dict(width=image.shape[1],height=image.shape[0])
                directory=ROOT/'outputs/real/interface_check';directory.mkdir(parents=True,exist_ok=True)
                (directory/f'{port}_{key}.jpg').write_bytes(data)
            except HTTPError as exc:image_info[key]=dict(http_error=exc.code)
        report[str(port)]=dict(environment=state['environment'],readiness=state['readiness'],streams=state['streams'],
                               detector=state.get('detector'),detected_people=state.get('detected_people'),
                               localized_people=state.get('localized_people'),observations=state['observations'],
                               sync=state['sync'],images=image_info,live_fraction={key:round(sum(s.get('readiness',{}).get(key,False) for s in items)/len(items),2)
                               for key in ('rgb','depth','lidar','pose','joints')},map=state['map']|{'preview':None})
    assert states[8991]['environment']['id']!=states[8992]['environment']['id']
    if args.record:
        for port in samples:assert not states[port]['recording'];assert post(f'http://127.0.0.1:{port}','record')==202
        time.sleep(4)
        for port in samples:
            assert post(f'http://127.0.0.1:{port}','record')==202
        time.sleep(1)
        for port in samples:
            state=json.loads(get(f'http://127.0.0.1:{port}','/api/state'))
            assert not state['recording'] and state['last_output']
            report[str(port)]['recording']=state['last_output']
    path=args.output;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
