"""Process only measured inputs, retaining explicit frame/time readiness."""
from __future__ import annotations

import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .real_data import transform_points, pinhole_rgb, align_depth
from .sensors import SensorFrame
from .perception import Detection, fuse, annotate, Tracker
from .real_detector import PersonDetector


def pose_matrix(pose):
    T=np.eye(4); T[:3,:3]=Rotation.from_quat(pose['quaternion_xyzw']).as_matrix(); T[:3,3]=pose['position']
    return T


class RollingCloud:
    """Time-limited measured endpoints; no free-space or static/dynamic claims."""
    def __init__(self, cfg):
        self.cfg=cfg; self.voxels={}; self.frame=None

    def update(self, points, frame, now):
        if self.frame!=frame:self.voxels.clear(); self.frame=frame
        keys=np.unique(np.floor(points/self.cfg['resolution']).astype(np.int64),axis=0)
        for key in keys:self.voxels[tuple(key)]=now
        cutoff=now-self.cfg['retain_seconds']
        self.voxels={key:seen for key,seen in self.voxels.items() if seen>=cutoff}
        limit=self.cfg['max_voxels']
        if len(self.voxels)>limit:
            self.voxels=dict(sorted(self.voxels.items(),key=lambda item:item[1],reverse=True)[:limit])

    def points(self, now):
        cutoff=now-self.cfg['retain_seconds']
        self.voxels={key:seen for key,seen in self.voxels.items() if seen>=cutoff}
        return (np.array(list(self.voxels),float)+.5)*self.cfg['resolution'] if self.voxels else np.empty((0,3))

    def image(self, points):
        xmin,xmax,ymin,ymax=self.cfg['bounds']; res=self.cfg['resolution']
        h,w=int(np.ceil((ymax-ymin)/res)),int(np.ceil((xmax-xmin)/res))
        image=np.full((h,w,3),[21,30,39],np.uint8)
        p=points[(points[:,2]>.12)&(points[:,2]<2)]
        cells=np.floor((p[:,:2]-[xmin,ymin])/res).astype(int)
        good=(cells[:,0]>=0)&(cells[:,0]<w)&(cells[:,1]>=0)&(cells[:,1]<h)
        cells=cells[good]; image[cells[:,1],cells[:,0]]=[116,198,188]
        return np.flipud(image).copy()


class RealSession:
    def __init__(self, source, cfg, profile, render=True):
        self.source=source; self.cfg=cfg; self.profile=profile
        self.start=time.monotonic(); self.seq=0; self.last_rgb_seq=None; self.last_map_seq=None
        self.rgb_cache=None; self.fusion_cache=None; self.aligned=None; self.observations=[]; self.cached_fused=0
        self.last_processing={}; self.tracker=Tracker(); self.track_frame=None; self.tracks=[]
        self.aligned_stamp=None
        self.cloud=RollingCloud(cfg['map']); self.trail=[]; self.last_odom_seq=None
        self.view=None; self.view_error=None
        if render:
            try:
                from .real_view import PassiveView
                self.view=PassiveView()
            except Exception as exc:self.view_error=f'{type(exc).__name__}: {exc}'
        if not hasattr(source,'person_detector'):source.person_detector=PersonDetector(cfg['detector'])
        self.detector=source.person_detector

    def reset(self):
        self.tracker=Tracker(); self.tracks=[]; self.trail=[]; self.track_frame=None
        self.cloud=RollingCloud(self.cfg['map']); self.last_map_seq=None

    def detect(self, rgb, key=None):
        return self.detector.detect(rgb,key)

    def snapshot(self, follow=True, buffer=None):
        if self.source.failure:raise RuntimeError(self.source.failure)
        now=time.monotonic(); age=self.cfg['freshness_seconds']; tol=self.cfg['sync_tolerance_seconds']
        buf=buffer if buffer is not None else self.source.buffer.freeze(); tf=self.source.transforms
        live=lambda key:buf.latest(key,age,now)
        rgb=live('rgb'); raw_depth=live('depth'); lidar=live('lidar'); odom=live('odom'); joints=live('joints')
        ci=buf.latest('color_info'); di=buf.latest('depth_info')
        pose=odom.value if odom else None
        if odom:
            tf.add(odom.frame,pose['child_frame'],pose['position'],pose['quaternion_xyzw'],odom.stamp,odom.received)
            if odom.seq!=self.last_odom_seq:
                self.trail.append(pose['position'][:2]); self.trail=self.trail[-1000:]; self.last_odom_seq=odom.seq
        depth=buf.nearest('depth',rgb.stamp,tol,age,now) if rgb else None
        lidar_pair=buf.nearest('lidar',rgb.stamp,tol,age,now) if rgb else None
        lookup=lambda target,source,stamp:tf.lookup(target,source,stamp,tol,age,now)
        depth_tf=lookup(rgb.frame,depth.frame,rgb.stamp) if rgb and depth else None
        lidar_tf=lookup(rgb.frame,lidar_pair.frame,rgb.stamp) if rgb and lidar_pair else None
        color_ok=bool(ci and rgb and ci.frame==rgb.frame and rgb.value.shape[:2]==(ci.value['height'],ci.value['width']))
        depth_ok=bool(di and depth and di.frame==depth.frame and depth.value.shape==(di.value['height'],di.value['width']))
        readiness=dict(rgb=bool(rgb),depth=bool(raw_depth),lidar=bool(lidar),pose=bool(odom),joints=bool(joints),
                       color_intrinsics=color_ok,depth_intrinsics=depth_ok,depth_rgb_sync=bool(depth),
                       depth_to_color_tf=depth_tf is not None,depth_aligned=False,
                       lidar_rgb_sync=bool(lidar_pair),lidar_to_color_tf=lidar_tf is not None,
                       detector=self.detector.kind if self.detector.kind!='none' else 'disabled',fusion_ready=False,world_tracking=False)
        if rgb and rgb.seq!=self.last_rgb_seq:
            self.last_rgb_seq=rgb.seq; self.aligned=None; self.aligned_stamp=None; self.observations=[]; self.cached_fused=0
            self.rgb_cache=rgb.value.copy(); self.fusion_cache=self.rgb_cache.copy(); self.last_processing={}
            try:
                if color_ok:
                    self.rgb_cache=pinhole_rgb(rgb.value,ci.value)
                if color_ok and depth_ok and depth_tf is not None:
                    self.aligned=align_depth(depth.value,di.value,ci.value,depth_tf,self.cfg['depth_rectified'])
                    self.aligned_stamp=depth.stamp
                dets=self.detect(self.rgb_cache,(rgb.seq,ci.seq if color_ok else None))
                K=ci.value['K'] if color_ok else np.eye(3)
                points=transform_points(lidar_pair.value,lidar_tf) if color_ok and lidar_tf is not None else np.empty((0,3))
                frame=SensorFrame(rgb.stamp or 0,self.rgb_cache,self.aligned if self.aligned is not None else np.zeros(rgb.value.shape[:2],np.float32),
                                  points,np.zeros(3),np.eye(3),np.zeros(3),np.eye(3),K)
                if self.aligned is not None:dets=fuse(frame,dets)
                self.fusion_cache=annotate(frame,dets)
                self.cached_fused=sum(d.source=='rgbd+lidar' for d in dets)
                self.observations=[dict(kind=d.kind,bbox=d.bbox,position=d.position.tolist() if d.position is not None else None,
                                        position_frame=rgb.frame,source=d.source,lidar_points=d.lidar_count,confidence=d.confidence) for d in dets]
                world_tf=lookup(odom.frame,rgb.frame,rgb.stamp) if odom else None
                if world_tf is not None and self.aligned is not None:
                    if self.track_frame!=odom.frame:self.tracker=Tracker(); self.track_frame=odom.frame
                    for d in dets:
                        if d.position is not None:d.position=transform_points(d.position[None,:],world_tf)[0]
                    self.tracks=self.tracker.update(dets,rgb.stamp)
                    self.last_processing['world_tracking']=True
                self.last_processing.update(depth_aligned=self.aligned is not None,
                    fusion_ready=bool(self.aligned is not None and lidar_tf is not None and self.detector.kind!='none'),
                    projected_points=len(points),rgb_stamp=rgb.stamp,depth_stamp=self.aligned_stamp,
                    lidar_stamp=lidar_pair.stamp if lidar_tf is not None else None)
            except (ValueError,cv2.error) as exc:self.last_processing['error']=str(exc)
        if rgb:
            readiness.update({key:self.last_processing.get(key,False) for key in ('depth_aligned','fusion_ready','world_tracking')})
            readiness['depth_aligned'] &= bool(depth and depth_tf is not None and color_ok and depth_ok)
            readiness['fusion_ready'] &= bool(depth and lidar_pair and depth_tf is not None and lidar_tf is not None)
            readiness['world_tracking'] &= bool(odom and lookup(odom.frame,rgb.frame,rgb.stamp) is not None)
        if not readiness['world_tracking']:self.tracks=[]
        map_sample=live('map_cloud'); native_points=None; native_frame=None; map_sync=False
        if map_sample:
            map_odom=buf.nearest('odom',map_sample.stamp,tol,age,now)
            if map_odom:
                map_sync=True; native_frame=map_odom.frame
                if map_sample.frame==native_frame:native_points=map_sample.value
                else:
                    T=lookup(map_odom.value['child_frame'],map_sample.frame,map_sample.stamp)
                    if T is not None:native_points=transform_points(map_sample.value,pose_matrix(map_odom.value)@T)
        if native_points is not None and map_sample.seq!=self.last_map_seq:
            self.last_map_seq=map_sample.seq
            if self.profile['module']=='mapping':self.cloud.update(native_points,native_frame,now)
        # MID360 mapping is enabled only with calibrated frame transforms and header-time odometry.
        if native_points is None and lidar:
            lidar_odom=buf.nearest('odom',lidar.stamp,tol,age,now)
            if lidar_odom:
                T=lookup(lidar_odom.value['child_frame'],lidar.frame,lidar.stamp)
                if T is not None:
                    native_points=transform_points(lidar.value,pose_matrix(lidar_odom.value)@T); native_frame=lidar_odom.frame
                    if self.profile['module']=='mapping' and ('lidar',lidar.seq)!=self.last_map_seq:
                        self.last_map_seq=('lidar',lidar.seq); self.cloud.update(native_points,native_frame,now)
        map_points=self.cloud.points(now); readiness['map_cloud']=native_points is not None; readiness['map_pose_sync']=map_sync
        warnings=[]
        if not readiness['lidar_to_color_tf']:warnings.append('雷达与相机外参尚未确认，MID360 图像投影和融合等待标定。')
        clock_delta=lidar.stamp-odom.stamp if lidar and odom and lidar.stamp is not None and odom.stamp is not None else None
        if clock_delta is not None and abs(clock_delta)>2:
            warnings.append(f'MID360 与机身里程计时间戳相差约 {clock_delta:.1f} 秒；跨源地图与世界跟踪已禁用。')
        if self.detector.kind=='hog':warnings.append('真实图像采用 HOG 基础行人检测；遮挡与上半身画面容易漏检。')
        if self.detector.kind!='none':warnings.append('当前真实检测仅启用行人类别；未配置推车检测，不代表已完成多类别验收。')
        if not readiness['world_tracking']:warnings.append('目标世界坐标跟踪等待相机到里程计坐标变换及同一时钟。')
        if self.view_error:warnings.append('三维模型渲染不可用：'+self.view_error)
        if self.last_processing.get('error'):warnings.append(self.last_processing['error'])
        images={}
        if rgb:
            images['rgb']=self.rgb_cache; images['fusion']=self.fusion_cache
        if raw_depth:
            dep=self.aligned if rgb and readiness['depth_aligned'] else raw_depth.value
            image=cv2.applyColorMap(np.uint8(np.clip(dep/10,0,1)*255),cv2.COLORMAP_TURBO)[...,::-1].copy()
            image[dep==0]=[15,22,30]; images['depth']=image
        images['map']=self.cloud.image(map_points)
        if self.view:
            display_pose=pose
            if display_pose is None and joints:
                display_pose=dict(position=[0,0,0],quaternion_xyzw=joints.value['quaternion_xyzw'])
            images['overview']=self.view.image(display_pose,joints.value['positions'] if joints else None,
                                              native_points if odom and native_frame==odom.frame else None,follow)
        self.seq+=1
        q=pose['quaternion_xyzw'] if pose else None
        yaw=float(Rotation.from_quat(q).as_euler('xyz')[2]) if q else None
        state=dict(source='real',status='running' if any(readiness[k] for k in ('rgb','lidar','pose')) else 'waiting',
                   environment=self.profile,time=round(now-self.start,3),seq=self.seq,readiness=readiness,warnings=warnings,
                   streams=buf.status(list(self.cfg['topics'])+['tf','tf_static'],age,time.monotonic()),topics=self.cfg['topics'],
                   robot=dict(position=pose['position'] if pose else None,quaternion_xyzw=q,yaw=yaw,
                              frame=odom.frame if odom else None,trail=self.trail.copy(),joints=joints.value['positions'] if joints else None,
                              model_reference='measured-odometry' if odom else 'orientation-only-at-origin'),
                   observations=self.observations if rgb else [],tracks=self.tracks,fused=self.cached_fused if rgb and readiness['fusion_ready'] else 0,
                   detected_people=sum(d['kind']=='person' for d in self.observations) if rgb else 0,
                   localized_people=sum(d['kind']=='person' and d['position'] is not None for d in self.observations) if rgb else 0,
                   detector=dict(self.detector.info),
                   point_count=len(lidar.value) if lidar else 0,
                   point_preview=lidar.value[::max(1,len(lidar.value)//1800)].round(3).tolist() if lidar else [],
                   point_frame=lidar.frame if lidar else None,
                   map=dict(kind='rolling-measured-endpoints',frame=self.cloud.frame,bounds=self.cfg['map']['bounds'],
                            resolution=self.cfg['map']['resolution'],voxel_count=len(map_points),retain_seconds=self.cfg['map']['retain_seconds'],
                            preview=map_points[::max(1,len(map_points)//2200)].round(3).tolist()),
                   processing=self.last_processing if rgb else {},
                   sync=dict(mode='header-timestamps',tolerance_seconds=tol,
                             rgb_depth_delta=depth.stamp-rgb.stamp if depth and rgb else None,
                             rgb_lidar_delta=lidar_pair.stamp-rgb.stamp if lidar_pair and rgb else None,
                             lidar_odom_delta=clock_delta),
                   control=dict(mode='read-only',motion_publishers=0),
                   sensor=dict(width=rgb.value.shape[1] if rgb else None,height=rgb.value.shape[0] if rgb else None))
        arrays=dict(rgb=self.rgb_cache if rgb else None,raw_depth=raw_depth.value if raw_depth else None,
                    aligned_depth=self.aligned if rgb and readiness['depth_aligned'] else None,
                    lidar=lidar.value if lidar else None,map_points=map_points,
                    rgb_stamp=np.array(rgb.stamp) if rgb else None,
                    raw_depth_stamp=np.array(raw_depth.stamp) if raw_depth else None,
                    aligned_depth_stamp=np.array(self.aligned_stamp) if readiness['depth_aligned'] else None,
                    lidar_stamp=np.array(lidar.stamp) if lidar else None,
                    color_K=ci.value['K'] if ci else None,color_D=ci.value['D'] if ci else None,
                    depth_K=di.value['K'] if di else None,depth_D=di.value['D'] if di else None,
                    color_from_depth=depth_tf,color_from_lidar=lidar_tf)
        return state,images,arrays

    def close(self):
        if self.view:self.view.close()
