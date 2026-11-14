"""Read-only real RGB/depth/LiDAR projection diagnostic; never estimates calibration."""
from pathlib import Path
import argparse
import json
import sys
import time
import cv2
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from go2sim.real_ros import RealInput
from go2sim.real_data import align_depth, pinhole_rgb, transform_points


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=6)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    cfg=yaml.safe_load((ROOT/'configs/real_go2.yaml').read_text())
    (args.output/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    source=RealInput(cfg);rows=[];last=-1;missing=[]
    try:
        deadline=time.monotonic()+35
        while len(rows)<args.frames and time.monotonic()<deadline:
            buffer=source.buffer.freeze();rgb=buffer.latest('rgb',fresh=2)
            ci=buffer.latest('color_info');di=buffer.latest('depth_info')
            if not rgb or rgb.seq==last or not ci or not di:time.sleep(.05);continue
            depth=buffer.nearest('depth',rgb.stamp,.1,2)
            lidar=buffer.nearest('lidar',rgb.stamp,.1,2)
            if not depth or not lidar:time.sleep(.05);continue
            Tcd=source.transforms.lookup(ci.frame,di.frame)
            Tcl=source.transforms.lookup(ci.frame,lidar.frame)
            if Tcd is None or Tcl is None:
                missing=[ci.frame,di.frame,lidar.frame];time.sleep(.05);continue
            image=pinhole_rgb(rgb.value,ci.value)
            aligned=align_depth(depth.value,di.value,ci.value,Tcd,cfg['depth_rectified'])
            points=transform_points(lidar.value,Tcl);points=points[points[:,2]>.15]
            K=ci.value['K'];uv=np.rint(points[:,:2]/points[:,2:3]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int)
            h,w=image.shape[:2];visible=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            uv=uv[visible];points=points[visible];z=aligned[uv[:,1],uv[:,0]];valid=z>0
            residual=np.abs(points[valid,2]-z[valid])
            row=dict(rgb_stamp=rgb.stamp,depth_stamp=depth.stamp,lidar_stamp=lidar.stamp,
                     lidar_minus_rgb_seconds=lidar.stamp-rgb.stamp,depth_minus_rgb_seconds=depth.stamp-rgb.stamp,
                     lidar_points=len(lidar.value),projected_points=len(points),valid_depth_pairs=int(valid.sum()),
                     median_absolute_depth_delta_m=float(np.median(residual)) if len(residual) else None,
                     p95_absolute_depth_delta_m=float(np.quantile(residual,.95)) if len(residual) else None)
            overlay=image.copy()
            for (x,y),p in zip(uv,points):
                depth_color=int(np.clip(p[2]/8,0,1)*255)
                cv2.circle(overlay,(int(x),int(y)),1,(255-depth_color,220,depth_color),-1)
            index=len(rows)
            cv2.imwrite(str(args.output/f'{index:02d}_projection.jpg'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
            np.savez_compressed(args.output/f'{index:02d}_sensors.npz',rgb=image,raw_depth_m=depth.value,
                                aligned_depth_m=aligned,lidar_xyz=lidar.value,K=K,
                                color_from_depth=Tcd,color_from_lidar=Tcl)
            rows.append(row);last=rgb.seq
        report=dict(status='captured' if len(rows)==args.frames else 'incomplete',frames=rows,missing_transform_frames=missing,
                    interpretation='Scene projection/depth-consistency diagnostic using user-confirmed mounting. Occlusion and different surfaces affect residuals. This is not an extrinsic calibration accuracy certificate.',
                    live_sources=source.buffer.status(['rgb','depth','lidar','odom','tf_static'],2))
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2))
        if len(rows)!=args.frames:raise RuntimeError('Incomplete real sensor diagnostic; see report.json')
    finally:source.close()


if __name__=='__main__':main()
