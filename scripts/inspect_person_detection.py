"""Read-only capture of real dashboard frames and detector diagnostics."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def get(path):
    with urlopen('http://127.0.0.1:8991'+path,timeout=8) as response:return response.read()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--frames',type=int,default=6)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/real/person_diagnostics')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    hog=cv2.HOGDescriptor();hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    report=[]
    deadline=time.monotonic()+12
    while time.monotonic()<deadline:
        state=json.loads(get('/api/state'))
        if state.get('readiness',{}).get('rgb'):break
        time.sleep(.2)
    else:raise RuntimeError('No live RGB frames within 12 seconds')
    for index in range(args.frames):
        state=json.loads(get('/api/state'))
        raw=get('/image/rgb.jpg');annotated=get('/image/fusion.jpg')
        (args.output/f'{index:02d}_rgb.jpg').write_bytes(raw)
        (args.output/f'{index:02d}_fusion.jpg').write_bytes(annotated)
        (args.output/f'{index:02d}_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2))
        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);h,w=bgr.shape[:2]
        work=cv2.resize(bgr,(640,max(128,int(h*640/w))))
        # Relaxed scores are diagnostics only; do not change live detections.
        boxes,scores=hog.detectMultiScale(work,hitThreshold=-.5,winStride=(8,8),padding=(8,8),scale=1.08)
        item=dict(index=index,time=state['time'],seq=state['seq'],readiness=state['readiness'],
                  rgb=state['streams']['rgb'],observations=state['observations'],processing=state.get('processing'),
                  detector=state.get('detector'),detected_people=state.get('detected_people'),localized_people=state.get('localized_people'),
                  hog_candidates=[dict(box=(box/(640/w)).astype(int).tolist(),score=float(score)) for box,score in zip(boxes,scores)],
                  image_shape=[h,w],mean_brightness=round(float(bgr.mean()),1))
        report.append(item);print(json.dumps(item,ensure_ascii=False),flush=True)
        if index+1<args.frames:time.sleep(1)
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
