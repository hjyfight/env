"""Validate exported recordings and choose a cover frame with visible tracks."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
results=[]
scenes=sys.argv[1:] or ['perimeter','building_rooms']
for scene in scenes:
    directory=ROOT/'outputs'/scene
    if not directory.exists():
        continue
    summary=json.loads((directory/'summary.json').read_text())
    frames=[json.loads(line) for line in (directory/'telemetry.jsonl').read_text().splitlines()]
    assert len(frames)==summary['recorded_frames']
    assert summary['error'] is None and summary['metrics']['max_observed_tracks']==2
    assert any(s['fused']==2 for s in frames)
    assert all(s['actor_count']==2 for s in frames)
    cover=max(range(len(frames)),key=lambda i:(frames[i]['fused'],sum(tr['observed'] for tr in frames[i]['tracks']),-sum(not tr['observed'] for tr in frames[i]['tracks']),min(i,20)))
    capture=cv2.VideoCapture(str(directory/'demo.mp4'))
    decoded=0
    while True:
        ok,image=capture.read()
        if not ok:
            break
        assert image.shape==(720,1280,3)
        if decoded==cover:
            cv2.imwrite(str(directory/'preview.jpg'),image)
        decoded+=1
    capture.release()
    assert decoded==len(frames)
    samples=np.load(directory/'sensors_latest.npz')
    assert samples['rgb'].shape==(360,640,3)
    assert np.isfinite(samples['depth_m']).all() and np.isfinite(samples['points_world']).all()
    occupancy_path=directory/'occupancy.npy'
    if occupancy_path.exists():
        occupancy=np.load(occupancy_path)
        assert np.any(occupancy>65) and np.any((occupancy>=0)&(occupancy<35)) and np.any(occupancy==-1)
    results.append(dict(scene=scene,status='passed',decoded_frames=decoded,max_observed_tracks=summary['metrics']['max_observed_tracks'],fused_observations=summary['metrics']['fused_detections'],video_bytes=(directory/'demo.mp4').stat().st_size))
(ROOT/'outputs/recording_check.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
