"""Record actual input snapshots and source/arrival metadata, separate from simulation."""
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from .world import ROOT


class RealRecorder:
    def __init__(self, profile, cfg, directory=None):
        self.directory=Path(directory or ROOT/profile['output_root']/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.directory.mkdir(parents=True,exist_ok=False)
        (self.directory/'snapshots').mkdir()
        (self.directory/'metadata.json').write_text(json.dumps(dict(source='real',environment=profile,config=cfg,
            snapshot_policy='1 Hz; invalid or stale arrays omitted',video_policy='display samples at configured FPS; source stamps in telemetry'),ensure_ascii=False,indent=2))
        self.log=(self.directory/'telemetry.jsonl').open('w'); self.videos={}; self.frames=0; self.last_snapshot=-1
        self.fps=cfg['display_hz']; self.closed=False

    def write(self, state, images, arrays):
        self.log.write(json.dumps(state,ensure_ascii=False,allow_nan=False)+'\n'); self.log.flush(); self.frames+=1
        for key in ('rgb','fusion','depth','overview'):
            if key not in images:continue
            image=images[key]; h,w=image.shape[:2]; writer=self.videos.get((key,w,h))
            if writer is None:
                writer=cv2.VideoWriter(str(self.directory/f'{key}_{w}x{h}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(w,h))
                if not writer.isOpened():raise RuntimeError(f'Cannot create {key} video')
                self.videos[(key,w,h)]=writer
            writer.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        second=int(state['time'])
        if second!=self.last_snapshot:
            self.last_snapshot=second
            np.savez_compressed(self.directory/'snapshots'/f'{state["seq"]:06d}.npz',**{k:v for k,v in arrays.items() if v is not None})

    def close(self, error=None):
        if not self.closed:
            for video in self.videos.values():video.release()
            self.log.close()
            (self.directory/'summary.json').write_text(json.dumps(dict(source='real',frames=self.frames,error=error),indent=2))
            self.closed=True
        return self.directory
